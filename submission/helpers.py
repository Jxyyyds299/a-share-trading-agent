"""helpers.py —— 策略纯函数模块（无 SDK 依赖，只允许标准库）。

设计原则：
- 全部函数为确定性纯函数：同样输入得到同样输出（selfcheck 的 fresh_instance 重放要求）；
- 策略的"可调旋钮"集中在本文件顶部，便于研究和路演讲解；
- 全主板版本：在主板可投资域内按动量选前 HOLDINGS_N 只、等权配置。
"""
from __future__ import annotations

import math
import statistics
from datetime import timedelta

# ===================== 策略配置（参数旋钮）=====================
PRICE_WINDOW_DAYS = 30          # 动量观察窗口（交易日）：用过去 30 天涨幅
NEWS_WINDOW_DAYS = 7            # 新闻观察窗口（自然日）
HOLDINGS_N = 30                 # 持仓数量：全市场选前 30 只，分散个股风险

NORMAL_POSITION = 0.7           # 正常总仓位（七成股票、三成现金）
DEFENSIVE_POSITION = 0.4        # 大模型判"防御"时的总仓位（四成）

# 主板代码前缀：沪市 60/601/603/605，深市 000/001/002/003
MAIN_BOARD_PREFIXES = ("60", "000", "001", "002", "003")
MIN_LISTING_DAYS = 60           # 次新股门槛：上市满 60 自然日，确保有足够历史
LOOKBACK_BUFFER_DAYS = 50       # 拉日线的自然日缓冲（覆盖 30 个交易日）


# ===================== 通用工具 =====================
def clamp(value: float, low: float, high: float) -> float:
    """把数值限制在 [low, high] 区间。"""
    return max(low, min(high, value))


def normalized_weights(weights: dict[str, float], total: float) -> dict[str, float]:
    """把非负权重等比缩放到给定总额 total（total ≤ 1.0）。

    作用：把"个股之间的相对比例"与"总仓位（股票 vs 现金）"解耦——
    改 total 时各股等比例放大/缩小，相对比例保持不变。
    退化输入（空表/非正权重/非正 total）返回空表。
    """
    cleaned = {
        symbol: float(value)
        for symbol, value in weights.items()
        if isinstance(symbol, str) and len(symbol) == 6 and symbol.isdigit()
        and isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(float(value)) and float(value) > 0.0
    }
    current = sum(cleaned.values())
    if not cleaned or current <= 0.0 or total <= 0.0:
        return {}
    scale = total / current
    return {symbol: round(value * scale, 6) for symbol, value in cleaned.items()}


# ===================== 标的模块（可投资域判断）=====================
def is_main_board(symbol: str) -> bool:
    """是否属于 A 股主板代码段。"""
    return isinstance(symbol, str) and symbol.startswith(MAIN_BOARD_PREFIXES)


def is_investable_security(
    symbol: str,
    name: str,
    listing_start,
    listing_end,
    as_of,
    min_listing_days: int = MIN_LISTING_DAYS,
) -> bool:
    """判断单只证券是否可投资。

    剔除：非主板、ST/*ST、已退市（listing_end 非空）、上市未满缓冲的次新股。
    该纯函数与 agent.py 中对 DataFrame 的向量化筛选逻辑保持一致，便于离线核对。
    """
    if not is_main_board(symbol):
        return False
    if isinstance(name, str) and "ST" in name:
        return False
    if listing_end is not None:
        return False
    if listing_start is None:
        return False
    if listing_start > as_of - timedelta(days=min_listing_days):
        return False
    return True


# ===================== 信号模块（动量）=====================
def momentum_scores(closes_by_symbol: dict[str, list[float]]) -> dict[str, float]:
    """动量打分：窗口内末价相对首价的涨幅，涨幅越大动量越强。

    输入 {symbol: 按时间排序的收盘价列表}，输出 {symbol: 涨幅}。
    数据不足（少于 2 个有效价）的标的不参与，保证缺数据时安全降级。
    """
    scores: dict[str, float] = {}
    for symbol, closes in closes_by_symbol.items():
        vals = [float(v) for v in closes if v and float(v) > 0.0]
        if len(vals) >= 2:
            past, now = vals[0], vals[-1]
            scores[symbol] = (now - past) / past
    return scores


def risk_adjusted_momentum_scores(
    closes_by_symbol: dict[str, list[float]],
) -> dict[str, float]:
    """风险调整动量打分：窗口内日均收益率 ÷ 日收益率标准差。

    与原始动量只看涨幅不同，这里衡量"每承担一单位波动换来的收益"，
    能把高波动题材股排到后面。标准差用总体口径（pstdev，ddof=0），
    与回测 pandas 的 std(ddof=0) 对齐；至少需要 3 个有效价（2 个收益点）。
    """
    scores: dict[str, float] = {}
    for symbol, closes in closes_by_symbol.items():
        vals = [float(v) for v in closes if v and float(v) > 0.0]
        if len(vals) >= 3:
            rets = [vals[i] / vals[i - 1] - 1.0 for i in range(1, len(vals))]
            std = statistics.pstdev(rets)
            if std > 0.0:
                scores[symbol] = statistics.mean(rets) / std
    return scores


def rank_and_pick(scores: dict[str, float], n: int) -> list[tuple[str, float]]:
    """按动量降序排名，取前 n 名，返回 [(symbol, score), ...]。

    用 (score, symbol) 双键排序：分数相同时按代码确定性打破平局，
    保证结果可复现（fresh_instance 安全）。
    """
    ranked = sorted(scores.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    return ranked[:n]


def build_top_n_weights(scores: dict[str, float], n: int, total: float) -> dict[str, float]:
    """全市场选股：按动量选前 n 只、等权，并缩放到总仓位 total。

    等权（相对权重均为 1）简单稳健、不依赖个别股票，最后由
    normalized_weights 统一缩放到总仓位。
    """
    picked = rank_and_pick(scores, n)
    if not picked:
        return {}
    raw = {symbol: 1.0 for symbol, _ in picked}
    return normalized_weights(raw, total)


__all__ = [
    "PRICE_WINDOW_DAYS", "NEWS_WINDOW_DAYS", "HOLDINGS_N",
    "NORMAL_POSITION", "DEFENSIVE_POSITION", "MAIN_BOARD_PREFIXES",
    "MIN_LISTING_DAYS", "LOOKBACK_BUFFER_DAYS",
    "clamp", "normalized_weights", "is_main_board", "is_investable_security",
    "momentum_scores", "risk_adjusted_momentum_scores",
    "rank_and_pick", "build_top_n_weights",
]
