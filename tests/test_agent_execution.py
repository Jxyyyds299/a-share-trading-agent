# -*- coding: utf-8 -*-
"""on_market_update 盘中执行路径测试。

核心是一组回归测试，锁定“完整目标组合”语义：掉出目标的旧持仓必须被清掉，
持仓数量不得逐天累积（修复前的持仓发散 bug）。其余用例覆盖各 HOLD 分支与
T+1 / 涨跌停保护。
"""
from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

SUBMISSION = Path(__file__).resolve().parent.parent / "submission"
sys.path.insert(0, str(SUBMISSION))

import agent as A  # noqa: E402

SEQ = 7
EQUITY = 1_000_000.0
OK = SimpleNamespace(buy_allowed=True, sell_allowed=True)
NOBUY = SimpleNamespace(buy_allowed=False, sell_allowed=True)
NOSELL = SimpleNamespace(buy_allowed=True, sell_allowed=False)


def position(weight, price=10.0, quantity=10000, sellable=10000):
    return SimpleNamespace(
        weight=weight, mark_price=price, quantity=quantity,
        sellable_quantity=sellable)


def make_case(targets, held, statuses=None, *, can_rebalance=True,
              remaining=3, data_gaps=None, quality=None, feedback=None):
    """构造假 update / context / plan / state。statuses 键为 symbol。"""
    table = {}
    for symbol, st in (statuses or {}).items():
        table[(SEQ, symbol)] = st
    update = SimpleNamespace(
        last_sequence=SEQ,
        instrument_statuses=table,
        data_gaps=data_gaps or [],
        quality=quality or A.MarketDataQuality.COMPLETE,
        iter_bars=lambda: iter(()),
    )
    context = SimpleNamespace(
        execution_feedback=feedback,
        rebalance_policy=SimpleNamespace(
            can_rebalance=can_rebalance, remaining_rebalances=remaining),
        account=SimpleNamespace(
            equity=EQUITY, cash=0.0, positions=dict(held)),
    )
    plan = SimpleNamespace(target_weights=dict(targets))
    return update, context, plan, A.State()


def weights_of(result):
    """REBALANCE 返回权重 dict；HOLD 返回 None。"""
    if result.action != "REBALANCE":
        return None
    return dict(result.target_portfolio.weights)


class TestFullTargetPortfolio(unittest.TestCase):
    def test_dropped_holding_is_removed(self):
        # 回归：旧股 600099 不在新目标里，必须被清掉
        targets = {"600000": 0.2, "600001": 0.2, "600002": 0.2}
        held = {
            "600000": position(0.2), "600001": position(0.2),
            "600002": position(0.2), "600099": position(0.15),
        }
        statuses = {s: OK for s in list(targets) + ["600099"]}
        update, context, plan, state = make_case(targets, held, statuses)
        out = weights_of(A.Agent().on_market_update(update, context, plan, state))

        self.assertIsNotNone(out, "应发出调仓")
        self.assertEqual(set(out), set(targets))           # 旧股被剔除
        self.assertNotIn("600099", out)
        self.assertEqual(len(out), 3)                      # 持仓不发散
        self.assertAlmostEqual(sum(out.values()), 0.6, places=5)
        self.assertEqual(state.rebalances, 1)

    def test_no_legacy_accumulation_across_symbols(self):
        # 目标只含 2 只，当前有 5 只 → 结果严格 2 只，不残留任何旧仓
        targets = {"600000": 0.3, "600001": 0.3}
        held = {f"6000{90+i}": position(0.1) for i in range(5)}
        held["600000"] = position(0.3)
        held["600001"] = position(0.3)
        statuses = {s: OK for s in list(targets) + [k for k in held if k not in targets]}
        update, context, plan, state = make_case(targets, held, statuses)
        out = weights_of(A.Agent().on_market_update(update, context, plan, state))
        self.assertEqual(set(out), set(targets))
        self.assertEqual(len(out), 2)


class TestHoldBranches(unittest.TestCase):
    def test_alignment_holds(self):
        # 当前权重与目标一致（容差内）→ HOLD
        targets = {"600000": 0.2, "600001": 0.2}
        held = {"600000": position(0.2), "600001": position(0.2)}
        statuses = {s: OK for s in targets}
        update, context, plan, state = make_case(targets, held, statuses)
        result = A.Agent().on_market_update(update, context, plan, state)
        self.assertEqual(result.action, "HOLD")

    def test_data_gap_holds(self):
        targets = {"600000": 0.2}
        update, context, plan, state = make_case(
            targets, {}, data_gaps=["600000"])
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")

    def test_partial_quality_holds(self):
        targets = {"600000": 0.2}
        update, context, plan, state = make_case(
            targets, {}, quality=A.MarketDataQuality.PARTIAL)
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")

    def test_no_rebalance_quota_holds(self):
        targets = {"600000": 0.2}
        update, context, plan, state = make_case(
            targets, {}, can_rebalance=False)
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")
        update, context, plan, state = make_case(
            targets, {}, remaining=0)
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")

    def test_cooldown_holds(self):
        targets = {"600000": 0.2}
        update, context, plan, state = make_case(targets, {})
        state.cooldown_rounds = 2
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")
        # 冷却消耗一轮
        self.assertEqual(state.cooldown_rounds, 1)

    def test_empty_target_holds(self):
        update, context, plan, state = make_case({}, {})
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")

    def test_missing_status_holds(self):
        # 停牌：instrument_statuses 无记录
        targets = {"600000": 0.2}
        held = {"600000": position(0.1)}
        update, context, plan, state = make_case(targets, held, statuses={})
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")


class TestDirectionAndTPlusOne(unittest.TestCase):
    def test_buy_not_allowed_holds(self):
        targets = {"600000": 0.3}
        held = {"600000": position(0.1)}
        update, context, plan, state = make_case(
            targets, held, statuses={"600000": NOBUY})
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")

    def test_sell_not_allowed_holds(self):
        targets = {"600000": 0.1}
        held = {"600000": position(0.3)}
        update, context, plan, state = make_case(
            targets, held, statuses={"600000": NOSELL})
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")

    def test_insufficient_sellable_holds(self):
        # 当前 0.3（30000 股），目标 0.2（20000 股），需卖 10000 但可卖 0
        targets = {"600000": 0.2}
        held = {"600000": position(0.3, quantity=30000, sellable=0)}
        update, context, plan, state = make_case(
            targets, held, statuses={"600000": OK})
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")

    def test_liquidated_legacy_t1_holds(self):
        # 旧股要清仓但 T+1 不可卖 → 整笔 HOLD
        targets = {"600000": 0.2}
        held = {"600099": position(0.15, quantity=15000, sellable=0)}
        update, context, plan, state = make_case(
            targets, held, statuses={"600000": OK, "600099": OK})
        self.assertEqual(
            A.Agent().on_market_update(update, context, plan, state).action, "HOLD")


class TestFeedback(unittest.TestCase):
    def test_executed_feedback(self):
        fb = SimpleNamespace(status=A.ExecutionStatus.EXECUTED)
        targets = {"600000": 0.2}
        update, context, plan, state = make_case(
            targets, {"600000": position(0.1)},
            statuses={"600000": OK}, feedback=fb)
        A.Agent().on_market_update(update, context, plan, state)
        self.assertEqual(state.executions_seen, 1)
        self.assertEqual(state.last_feedback_code, "EXECUTED")

    def test_rejected_sets_cooldown(self):
        fb = SimpleNamespace(
            status=A.ExecutionStatus.REJECTED,
            rejection=SimpleNamespace(code="INSUFFICIENT_CASH"))
        targets = {"600000": 0.2}
        update, context, plan, state = make_case(
            targets, {"600000": position(0.1)},
            statuses={"600000": OK}, feedback=fb)
        result = A.Agent().on_market_update(update, context, plan, state)
        self.assertEqual(result.action, "HOLD")               # 冷却触发
        # 反馈置冷却 2，本轮冷却检查立即消耗 1，返回时剩 1（下一轮继续 HOLD）
        self.assertEqual(state.cooldown_rounds, 1)
        self.assertIn("INSUFFICIENT_CASH", state.rejections_seen)


if __name__ == "__main__":
    unittest.main()
