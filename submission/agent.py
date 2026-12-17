"""agent.py —— 全主板动量 + 大模型辅助的 A 股交易 Agent。

策略架构（5 个模块）：
  ① 标的 Universe：从 securities 动态构建主板可投资域（非 ST、非退市、非次新）；
  ② 信号 Signal：过去 PRICE_WINDOW_DAYS 个交易日的动量（涨幅）排序；
  ③ 仓位 Position：选前 HOLDINGS_N 只等权，正常总仓位 0.7，防御时降到 0.4；
  ④ 执行 Execution：目标组合未达成且条件允许时调仓，达成后 HOLD，控制换手；
  ⑤ 大模型 LLM：generate_json 对市场环境投票（momentum/neutral/defensive）。

工程底线：所有数据/LLM 调用单独 try/except 降级，异常绝不逃逸；
无实例级可变状态（跨轮信息全部放 State），满足 fresh_instance 重放。
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path

from pydantic import Field

from arena_sdk.agent import (
    ArenaAgent,
    ExecutionContext,
    ExecutionInitializationContext,
    StrategyContext,
)
from arena_sdk.data import DataRequest
from arena_sdk.errors import DataClientError, LLMClientError
from arena_sdk.exchange import PLANNING_FEEDBACK_PATH
from arena_sdk.execution import ExecutionResult, ExecutionStatus
from arena_sdk.market import MarketDataQuality, MarketUpdateBatch
from arena_sdk.payload import DailyPlan, ExecutionState

from helpers import (
    DEFENSIVE_POSITION,
    HOLDINGS_N,
    LOOKBACK_BUFFER_DAYS,
    MAIN_BOARD_PREFIXES,
    MIN_LISTING_DAYS,
    NEWS_WINDOW_DAYS,
    NORMAL_POSITION,
    PRICE_WINDOW_DAYS,
    build_top_n_weights,
    risk_adjusted_momentum_scores,
    normalized_weights,
)

# LLM 结构化输出的 JSON Schema：约束返回字段与允许取值
LLM_MODE_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["momentum", "neutral", "defensive"]},
        "confidence": {"type": "number"},
        "comment": {"type": "string"},
    },
    "required": ["mode", "confidence", "comment"],
    "additionalProperties": False,
}


class StrategyMode(str, Enum):
    MOMENTUM = "momentum"
    NEUTRAL = "neutral"
    DEFENSIVE = "defensive"


class Plan(DailyPlan):
    """当日盘前计划（返回后冻结、只读）。元素数控制在平台 256 上限内。"""
    universe: tuple[str, ...] = ()                       # 最终选中的标的（≤ HOLDINGS_N）
    target_weights: dict[str, float] = Field(default_factory=dict)
    mode: StrategyMode = StrategyMode.NEUTRAL
    signal_date: date
    generated_at: datetime                               # 运行时刻（带时区）
    investable_count: int = 0                            # 可投资域规模（标量，不放大对象）
    use_llm: bool = False
    degraded: bool = False
    headlines: list[str] = Field(default_factory=list)
    llm_note: str | None = None


class State(ExecutionState):
    """当日盘中工作状态（可改），所有跨轮信息放这里。"""
    rounds: int = 0
    rebalances: int = 0
    holds: int = 0
    executions_seen: int = 0
    rejections_seen: list[str] = Field(default_factory=list)
    last_feedback_code: str | None = None
    cooldown_rounds: int = 0


def _query_frame(context: StrategyContext, **kwargs: object) -> tuple[object, str]:
    """单资源查询 + 完整降级：成功返回 (DataFrame, 'ok')，失败返回 (None, 错误码)。"""
    try:
        return context.data.query(DataRequest(**kwargs)).read_all(), "ok"
    except DataClientError as exc:
        code = exc.error_info.code
        if code in ("DATA_SERVICE_UNAVAILABLE", "DATA_STREAM_INTERRUPTED"):
            try:
                return context.data.query(DataRequest(**kwargs)).read_all(), "ok"
            except DataClientError as retry:
                return None, retry.error_info.code
        return None, code


def _last_closed_session(cal_frame: object, cutoff: date) -> date | None:
    """从交易日历找 cutoff 之前最近的 SSE 开市日；失败返回 None。"""
    if cal_frame is None or not hasattr(cal_frame, "columns"):
        return None
    best = None
    for exchange, cal_date, is_open in zip(
        cal_frame["exchange"].tolist(),
        cal_frame["cal_date"].tolist(),
        cal_frame["is_open"].tolist(),
        strict=True,
    ):
        if exchange != "SSE" or str(is_open) != "1":
            continue
        if type(cal_date) is date and cal_date < cutoff:
            if best is None or cal_date > best:
                best = cal_date
    return best


def _investable_symbols(sec_frame: object, as_of: date) -> set[str]:
    """从 securities 全表向量化筛选主板可投资域：主板、非 ST、非退市、非次新。"""
    if sec_frame is None or not hasattr(sec_frame, "columns"):
        return set()
    keep = sec_frame["symbol"].str.startswith(MAIN_BOARD_PREFIXES)
    keep &= ~sec_frame["name"].str.contains("ST", na=False)
    keep &= sec_frame["listing_end_date"].isna()
    keep &= sec_frame["listing_start_date"] <= (as_of - timedelta(days=MIN_LISTING_DAYS))
    return set(sec_frame[keep]["symbol"].tolist())


def _window_closes(bars_frame: object, investable: set[str], window: int) -> dict[str, list[float]]:
    """从日线整理可投资域内每只标的最后 window 个交易日的收盘价列表。"""
    if bars_frame is None or not hasattr(bars_frame, "columns"):
        return {}
    sub = bars_frame[bars_frame["symbol"].isin(investable)]
    closes: dict[str, list[float]] = {}
    for symbol, grp in sub.groupby("symbol", sort=True):
        vals = [float(c) for c in grp["close"].tolist() if c and float(c) > 0.0]
        if len(vals) >= 2:
            closes[str(symbol)] = vals[-window:]
    return closes


class Agent(ArenaAgent):
    """全主板动量 + 大模型辅助 Agent。无实例级可变状态（fresh_instance 安全）。"""

    # ===================== 盘前规划 =====================
    def prepare_daily(self, context: StrategyContext) -> DailyPlan:
        # 最外层兜底：任何未预期异常也返回保守 Plan，保证当天有 Plan、日内仍有 46 轮决策
        try:
            return self._prepare_daily(context)
        except Exception:
            return Plan(
                signal_date=context.data_cutoff.date(),
                generated_at=context.run_time,
                degraded=True,
            )

    def _prepare_daily(self, context: StrategyContext) -> DailyPlan:
        cutoff = context.data_cutoff.date()
        plan = Plan(signal_date=cutoff, generated_at=context.run_time)

        # ---- ① 交易日历：确定"最近已收盘交易日"作为信号地平线 ----
        cal_frame, _ = _query_frame(
            context,
            resource_id="reference.market.trading_calendar",
            fields=("exchange", "cal_date", "is_open", "pretrade_date"),
        )
        last_closed = _last_closed_session(cal_frame, cutoff)
        if last_closed is None:
            last_closed = cutoff - timedelta(days=1)
        plan.signal_date = last_closed

        # ---- ① securities 全表：构建主板可投资域 ----
        sec_frame, sec_status = _query_frame(
            context,
            resource_id="reference.stock.securities",
            fields=("symbol", "exchange", "name", "listing_start_date", "listing_end_date"),
        )
        investable = _investable_symbols(sec_frame, last_closed)
        plan.investable_count = len(investable)
        if not investable:
            # 无法构建可投资域：保守降级，日内全程 HOLD
            plan.degraded = True
            plan.llm_note = f"可投资域为空，securities={sec_status}"
            return plan

        # ---- ② 全市场日线（一次拉取，<20 万行），再按可投资域过滤 ----
        bars_frame, bars_status = _query_frame(
            context,
            resource_id="market.stock.daily_bars",
            fields=("symbol", "trading_date", "close"),
            start_date=last_closed - timedelta(days=LOOKBACK_BUFFER_DAYS),
            end_date=last_closed,                       # 地平线钳制：绝不查到当天
        )
        window_closes = _window_closes(
            bars_frame, investable, PRICE_WINDOW_DAYS)

        # ---- ② 信号 + ③ 仓位：风险调整动量选前 N 只等权，正常总仓位 0.7 ----
        scores = risk_adjusted_momentum_scores(window_closes)
        plan.target_weights = build_top_n_weights(
            scores, HOLDINGS_N, NORMAL_POSITION)
        plan.universe = tuple(plan.target_weights.keys())
        if not plan.target_weights:
            plan.degraded = True
            plan.llm_note = f"目标为空，bars={bars_status}"
            return plan

        # ---- 新闻（可选输入，供 LLM 参考）：失败不影响主流程 ----
        news_frame, _ = _query_frame(
            context,
            resource_id="text.news.eastmoney_articles",
            fields=("published_date", "document_id", "title"),
            start_date=last_closed - timedelta(days=NEWS_WINDOW_DAYS - 1),
            end_date=last_closed,
        )
        if news_frame is not None and "title" in news_frame.columns:
            plan.headlines = [str(t) for t in news_frame["title"].tolist() if t][:5]

        # ---- ⑤ 大模型投票：判防御则把总仓位降到 0.4 ----
        mode = StrategyMode.NEUTRAL
        news_text = "；".join(plan.headlines) if plan.headlines else "暂无重大新闻"
        prompt = (
            "你是 A 股风控助手。结合近期新闻标题，为一个 A 股动量策略投票市场模式。"
            f"近期新闻：{news_text}。"
            "只返回 JSON 对象：mode 取 momentum/neutral/defensive 之一，"
            "confidence 为 0 到 1 的数字，comment 为简短中文判断。"
        )
        try:
            scored = context.llm.generate_json(
                prompt, LLM_MODE_SCHEMA, max_output_tokens=2048)
            plan.use_llm = True
            vote = scored.content.get("mode")
            if isinstance(vote, str):
                mode = StrategyMode(vote)
            comment = scored.content.get("comment")
            if isinstance(comment, str) and comment:
                plan.llm_note = comment[:120]
        except LLMClientError as exc:
            plan.use_llm = False
            plan.llm_note = f"LLM 降级：{exc.error_info.code}"

        plan.mode = mode
        if mode is StrategyMode.DEFENSIVE and plan.target_weights:
            plan.target_weights = normalized_weights(
                plan.target_weights, DEFENSIVE_POSITION)
            plan.universe = tuple(plan.target_weights.keys())

        self._write_feedback(plan)
        return plan

    # ===================== 开盘初始化 =====================
    def initialize_execution(
        self, context: ExecutionInitializationContext, plan: DailyPlan,
    ) -> ExecutionState:
        return State()

    # ===================== 盘中决策 =====================
    def on_market_update(
        self, update: MarketUpdateBatch, context: ExecutionContext,
        plan: DailyPlan, state: ExecutionState,
    ) -> ExecutionResult:
        state.rounds += 1

        # ---- 1) 先消化上一笔终态 ----
        feedback = context.execution_feedback
        if feedback is not None:
            if feedback.status is ExecutionStatus.EXECUTED:
                state.executions_seen += 1
                state.last_feedback_code = "EXECUTED"
            elif feedback.status is ExecutionStatus.REJECTED:
                rejection = feedback.rejection
                code = rejection.code if rejection is not None else "UNKNOWN"
                state.rejections_seen.append(code)
                state.last_feedback_code = code
                if code in ("INSUFFICIENT_CASH", "INPUT_SELLABLE_EXCEEDED"):
                    state.cooldown_rounds = 2
                elif code == "PLATFORM_EXECUTION_PRICE_TIMEOUT":
                    state.cooldown_rounds = 1

        def hold() -> ExecutionResult:
            state.holds += 1
            return ExecutionResult.hold(state=state)

        # ---- 2) 数据缺口：无法构造完整目标 → HOLD ----
        if update.quality is MarketDataQuality.PARTIAL or update.data_gaps:
            return hold()
        # ---- 3) 调仓额度（平台权威计数）----
        policy = context.rebalance_policy
        if not policy.can_rebalance or policy.remaining_rebalances <= 0:
            return hold()
        if state.cooldown_rounds > 0:
            state.cooldown_rounds -= 1
            return hold()

        # ---- 4) 完整目标组合：直接以盘前目标为准，不继承旧持仓 ----
        # 契约：target_weights 是“完整目标组合”，未列出的旧持仓目标权重为 0、
        # 应被清掉；不能再把旧持仓装回来，否则持仓会逐天累积发散。
        targets = dict(getattr(plan, "target_weights", {}) or {})
        if not targets:
            return hold()
        account = context.account
        session_total = round(sum(targets.values()), 6)
        combined = normalized_weights(dict(targets), session_total)

        # ---- 5) 目标与当前已基本一致 → HOLD，避免无效换手（容忍整手取整小偏差）----
        changed = False
        for s, w in combined.items():
            cur = account.positions[s].weight if s in account.positions else 0.0
            if abs(w - cur) > 0.01:
                changed = True
                break
        for s in account.positions:
            if s not in combined:
                changed = True
        if not changed:
            return hold()

        # ---- 6) 方向许可 + T+1 可卖量：任一不满足整笔 HOLD ----
        # 检查范围 = 目标组合 ∪ 现有持仓：要清仓的旧标的同样需要可卖。
        check_symbols = set(combined) | set(account.positions)
        for s in check_symbols:
            w = combined.get(s, 0.0)
            status = update.instrument_statuses.get((update.last_sequence, s))
            if status is None or status.buy_allowed is None or status.sell_allowed is None:
                return hold()
            pos = account.positions.get(s)
            cur_w = pos.weight if pos is not None else 0.0
            if w < cur_w:                          # 减持/清仓：检查可卖方向与 T+1
                if status.sell_allowed is not True:
                    return hold()
                if pos is not None and pos.sellable_quantity is not None:
                    price = pos.mark_price if pos.mark_price > 0 else 1.0
                    target_qty = int(w * account.equity / price / 100) * 100
                    if pos.quantity - target_qty > pos.sellable_quantity:
                        return hold()
            elif w > cur_w:                        # 加仓：检查可买方向
                if status.buy_allowed is not True:
                    return hold()

        state.rebalances += 1
        return ExecutionResult.rebalance_to(
            target_weights=combined, state=state)

    # ===================== 盘前反馈文件 =====================
    def _write_feedback(self, plan: Plan) -> None:
        """写 planning-output/feedback.md（给学生看的说明，非交易指令）；失败只降级。"""
        weight_text = ", ".join(f"{k}={v:.3f}" for k, v in plan.target_weights.items()) or "空仓"
        text = (
            "# 全主板动量+大模型 Agent 盘前反馈\n\n"
            f"- 信号日：{plan.signal_date.isoformat()}\n"
            f"- 可投资域规模：{plan.investable_count}；持仓数：{len(plan.target_weights)}\n"
            f"- 模式：{plan.mode.value}；LLM 参与：{plan.use_llm}\n"
            f"- 目标权重：{weight_text}\n"
        )
        if plan.llm_note:
            text += f"- 大模型备注：{plan.llm_note}\n"
        try:
            path = Path(PLANNING_FEEDBACK_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except OSError:
            pass


__all__ = ["Agent", "Plan", "State", "StrategyMode"]
