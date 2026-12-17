# -*- coding: utf-8 -*-
"""全主板动量策略回测（后复权，研究脚本，不进 submission）。

- 后复权价 = 原始收盘价 × 累计复权因子，消除分红送转的除权跳空；
- 可投资域：主板、非 ST、非退市、非次新（与 agent.py 同口径，基于当前快照，存在幸存者偏差）；
- 策略：动量排序选前 N 只、等权，总仓位 total；真实费率（佣金万2.5、印花税万5仅卖出）；
- 统一评估区间做窗口/持仓数/总仓位三组控制变量对照。
研究通道 LLM 关闭，本回测验证纯规则动量部分，大模型风控暂不体现。
"""
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# 定位到脚本自身所在目录，保证在任意电脑上都能找到同级的 data/ 目录
os.chdir(Path(__file__).resolve().parent)

COMMISSION_RATE = 0.00025
STAMP_TAX_RATE = 0.0005
PREFIXES = ('60', '000', '001', '002', '003')


def load_csvs(pattern, col):
    df = pd.concat([pd.read_csv(p, dtype={'symbol': str}) for p in sorted(Path('data').glob(pattern))],
                   ignore_index=True).drop_duplicates(['symbol', 'trading_date'])
    df['symbol'] = df['symbol'].str.zfill(6)
    return df.pivot(index='trading_date', columns='symbol', values=col).sort_index()


# ===================== 1. 后复权价格矩阵 =====================
raw = load_csvs('bars_*.csv', 'close')
fac = load_csvs('factor_*.csv', 'adjustment_factor')
fac = fac.reindex(index=raw.index, columns=raw.columns).ffill()   # 末尾缺因子时按前值延续
close = raw * fac
close.index = pd.to_datetime(close.index)
print('后复权矩阵:', close.shape, ' NaN 占比 %.2f%%' % (close.isna().mean().mean() * 100))

# ===================== 2. 可投资域 =====================
sec = pd.read_csv('data/securities.csv', dtype={'symbol': str}, encoding='utf-8-sig')
sec['symbol'] = sec['symbol'].str.zfill(6)
last_closed = close.index[-1].date()
keep = sec['symbol'].str.startswith(PREFIXES)
keep &= ~sec['name'].str.contains('ST', na=False)
keep &= sec['listing_end_date'].isna()
keep &= sec['listing_start_date'] <= (last_closed - timedelta(days=60)).isoformat()
investable = [s for s in sec[keep]['symbol'].tolist() if s in close.columns]
close = close[investable]
print('可投资域:', close.shape)

EVAL_START = close.index[60]      # 最长窗口(60)能产生信号，保证同区间公平


# ===================== 3. 回测引擎 =====================
def max_drawdown(nav):
    return float((nav / nav.cummax() - 1).min())


def signal_at(i, kind, window):
    """第 i 日的横截面打分。raw=原始涨幅；risk=风险调整动量（与 helpers 同口径）。"""
    if kind == 'raw':
        return (close.iloc[i] / close.iloc[i - window] - 1).dropna()
    window_slice = close.iloc[i - window + 1: i + 1]      # window 个收盘价，与 agent 一致
    rets = window_slice.pct_change(fill_method=None)
    return (rets.mean(axis=0) / rets.std(axis=0, ddof=0)).dropna()


def run_strategy(window, n, total, kind='risk', dynamic=False):
    nav = 1.0
    prev = {}
    out = {}
    for i in range(window, len(close) - 1):
        day_total = total_at(i, dynamic) if dynamic else total
        momentum = signal_at(i, kind, window)
        picked = momentum.nlargest(n).index.tolist()
        weights = {s: day_total / n for s in picked}

        buy = sell = 0.0
        for s in set(weights) | set(prev):
            d = weights.get(s, 0.0) - prev.get(s, 0.0)
            if d > 0:
                buy += d
            elif d < 0:
                sell += -d
        fee = buy * COMMISSION_RATE + sell * (COMMISSION_RATE + STAMP_TAX_RATE)

        p0, p1 = close.iloc[i], close.iloc[i + 1]
        ret = 0.0
        for s, w in weights.items():
            if pd.notna(p0[s]) and pd.notna(p1[s]) and p0[s] > 0:
                ret += w * (p1[s] / p0[s] - 1.0)
        nav *= (1 + ret - fee)
        out[close.index[i + 1]] = nav
        prev = weights
    return pd.Series(out)


def metrics(nav):
    nav = nav / nav.iloc[0]
    r = nav.pct_change().dropna()
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else float('nan')
    return nav.iloc[-1] - 1, max_drawdown(nav), sharpe


bench_ret = close.pct_change(fill_method=None).mean(axis=1).dropna()
bench = (1 + bench_ret).cumprod()

# 规则化风控（代理大模型防御判断）：等权指数跌破 20 日均线 → 防御
TREND_MA = 20
mkt_index = bench
mkt_ma = mkt_index.rolling(TREND_MA).mean()

NORMAL, DEFENSIVE = 0.7, 0.4


def total_at(i, dynamic):
    if not dynamic:
        return NORMAL
    if pd.isna(mkt_ma.iloc[i]):
        return NORMAL
    return DEFENSIVE if mkt_index.iloc[i] < mkt_ma.iloc[i] else NORMAL


def show(label, nav):
    seg = nav[nav.index >= EVAL_START]
    bseg = bench[bench.index >= EVAL_START]
    r, mdd, sh = metrics(seg)
    br = bseg.iloc[-1] / bseg.iloc[0] - 1
    print(f'{label:<16} 收益{r:7.2%}  回撤{mdd:7.2%}  夏普{sh:6.2f}  基准{br:7.2%}')


# ===================== 4. 选股改进对比 + 风险调整参数对照 =====================
print('\n统一评估区间:', EVAL_START.date(), '至', close.index[-1].date())

print('\n--- 选股信号对比（窗口30 / 持仓30 / 仓位0.7）---')
show('原始动量', run_strategy(30, 30, 0.7, kind='raw'))
show('风险调整动量', run_strategy(30, 30, 0.7, kind='risk'))

print('\n--- 风险调整：窗口对照（持仓30、仓位0.7）---')
for w in (20, 30, 60):
    show(f'WINDOW={w}', run_strategy(w, 30, 0.7, kind='risk'))

print('\n--- 风险调整：持仓数对照（窗口30、仓位0.7）---')
for n in (10, 30, 50):
    show(f'N={n}', run_strategy(30, n, 0.7, kind='risk'))

print('\n--- 风险调整：总仓位对照（窗口30、持仓30）---')
for t in (0.4, 0.7, 1.0):
    show(f'total={t}', run_strategy(30, 30, t, kind='risk'))

print('\n--- 风控对比（风险调整、窗口30、持仓30）---')
show('固定0.7', run_strategy(30, 30, 0.7, kind='risk'))
show('固定0.4', run_strategy(30, 30, 0.4, kind='risk'))
show('动态风控', run_strategy(30, 30, 0.7, kind='risk', dynamic=True))
