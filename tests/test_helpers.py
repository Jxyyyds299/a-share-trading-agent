# -*- coding: utf-8 -*-
"""helpers.py 纯函数单元测试：覆盖正常路径、边界与异常输入。

用法（在项目根目录）：
    ./.venv/Scripts/python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import math
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

SUBMISSION = Path(__file__).resolve().parent.parent / "submission"
sys.path.insert(0, str(SUBMISSION))

import helpers as H  # noqa: E402


class TestClamp(unittest.TestCase):
    def test_within_range(self):
        self.assertEqual(H.clamp(5, 0, 10), 5)

    def test_below_low(self):
        self.assertEqual(H.clamp(-3, 0, 10), 0)

    def test_above_high(self):
        self.assertEqual(H.clamp(99, 0, 10), 10)

    def test_boundaries(self):
        self.assertEqual(H.clamp(0, 0, 10), 0)
        self.assertEqual(H.clamp(10, 0, 10), 10)


class TestNormalizedWeights(unittest.TestCase):
    def test_scales_to_total(self):
        out = H.normalized_weights({"600000": 1.0, "000001": 1.0}, 0.7)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(sum(out.values()), 0.7, places=6)

    def test_relative_ratio_preserved(self):
        out = H.normalized_weights({"600000": 3.0, "000001": 1.0}, 0.8)
        # 相对比例 3:1 在缩放后保持
        self.assertAlmostEqual(out["600000"] / out["000001"], 3.0, places=5)

    def test_empty_input(self):
        self.assertEqual(H.normalized_weights({}, 0.7), {})

    def test_non_positive_total(self):
        self.assertEqual(H.normalized_weights({"600000": 1.0}, 0.0), {})
        self.assertEqual(H.normalized_weights({"600000": 1.0}, -0.5), {})

    def test_filters_invalid_keys_and_values(self):
        raw = {
            "600000": 1.0,          # 合法
            "300001": 1.0,          # 合法代码（值合法即可，函数不判板块）
            "ABCDEF": 1.0,          # 非数字代码
            "60000": 1.0,           # 长度不足 6
            "600001": 0.0,          # 零权重
            "000002": -1.0,         # 负权重
            "000003": float("nan"),
            "000004": float("inf"),
            "000005": True,         # bool 不接受
        }
        out = H.normalized_weights(raw, 0.7)
        self.assertEqual(set(out), {"600000", "300001"})


class TestMainBoard(unittest.TestCase):
    def test_main_board_prefixes_true(self):
        for s in ("600000", "601398", "603288", "000001", "001872", "002415", "003816"):
            self.assertTrue(H.is_main_board(s), s)

    def test_other_boards_false(self):
        for s in ("300750", "301001", "688981", "689009", "830799", "430047"):
            self.assertFalse(H.is_main_board(s), s)

    def test_non_string_false(self):
        self.assertFalse(H.is_main_board(600000))
        self.assertFalse(H.is_main_board(None))


class TestInvestableSecurity(unittest.TestCase):
    def setUp(self):
        self.as_of = date(2026, 11, 20)
        self.old_start = self.as_of - timedelta(days=365)

    def test_investable(self):
        self.assertTrue(H.is_investable_security(
            "600000", "浦发银行", self.old_start, None, self.as_of))

    def test_non_main_board(self):
        self.assertFalse(H.is_investable_security(
            "300750", "宁德时代", self.old_start, None, self.as_of))

    def test_st_names(self):
        self.assertFalse(H.is_investable_security(
            "600000", "ST某某", self.old_start, None, self.as_of))
        self.assertFalse(H.is_investable_security(
            "000001", "*ST某某", self.old_start, None, self.as_of))

    def test_delisted(self):
        self.assertFalse(H.is_investable_security(
            "600000", "浦发银行", self.old_start, date(2026, 10, 1), self.as_of))

    def test_missing_listing_start(self):
        self.assertFalse(H.is_investable_security(
            "600000", "浦发银行", None, None, self.as_of))

    def test_too_new(self):
        new_start = self.as_of - timedelta(days=20)   # 未满 60 天
        self.assertFalse(H.is_investable_security(
            "600000", "新股", new_start, None, self.as_of))


class TestMomentumScores(unittest.TestCase):
    def test_basic_return(self):
        out = H.momentum_scores({"600000": [10.0, 11.0, 12.0]})
        self.assertAlmostEqual(out["600000"], 0.2, places=6)

    def test_insufficient_data(self):
        self.assertEqual(H.momentum_scores({"600000": [10.0]}), {})
        self.assertEqual(H.momentum_scores({"600000": []}), {})

    def test_filters_non_positive(self):
        out = H.momentum_scores({"600000": [10.0, 0.0, 11.0]})
        # 0 被剔除后剩 [10, 11]
        self.assertAlmostEqual(out["600000"], 0.1, places=6)


class TestRiskAdjustedMomentum(unittest.TestCase):
    def test_steady_beats_volatile(self):
        # 同样首尾涨幅，低波动路径应得更高分
        steady = [10.0, 10.1, 10.2, 10.3, 10.4]
        volatile = [10.0, 10.5, 9.9, 10.8, 10.4]
        out = H.risk_adjusted_momentum_scores(
            {"600000": steady, "000001": volatile})
        self.assertGreater(out["600000"], out["000001"])

    def test_zero_volatility_excluded(self):
        # 价格恒定：每日收益严格为 0、pstdev=0，无法定义风险调整收益，不参与
        out = H.risk_adjusted_momentum_scores(
            {"600000": [10.0, 10.0, 10.0, 10.0]})
        self.assertNotIn("600000", out)

    def test_insufficient_data(self):
        self.assertEqual(H.risk_adjusted_momentum_scores({"600000": [10, 11]}), {})

    def test_known_calculation(self):
        vals = [10.0, 11.0, 10.5, 11.2]
        rets = [vals[i] / vals[i - 1] - 1 for i in range(1, 4)]
        expected = (sum(rets) / len(rets)) / math.sqrt(
            sum((x - sum(rets) / len(rets)) ** 2 for x in rets) / len(rets))
        out = H.risk_adjusted_momentum_scores({"600000": vals})
        self.assertAlmostEqual(out["600000"], expected, places=9)


class TestRankAndPick(unittest.TestCase):
    def test_descending_order_and_limit(self):
        scores = {"A": 0.1, "B": 0.5, "C": 0.3}
        out = H.rank_and_pick(scores, 2)
        self.assertEqual([s for s, _ in out], ["B", "C"])

    def test_tie_broken_by_symbol(self):
        scores = {"000002": 0.5, "000001": 0.5}
        out = H.rank_and_pick(scores, 2)
        # 分数相同，代码字典序大的在前（reverse=True）
        self.assertEqual([s for s, _ in out], ["000002", "000001"])

    def test_n_larger_than_count(self):
        out = H.rank_and_pick({"600000": 0.1}, 5)
        self.assertEqual(len(out), 1)


class TestBuildTopNWeights(unittest.TestCase):
    def test_equal_weight_and_total(self):
        scores = {f"60000{i}": 0.1 * i for i in range(1, 6)}
        out = H.build_top_n_weights(scores, 4, 0.7)
        self.assertEqual(len(out), 4)
        weights = list(out.values())
        for w in weights[1:]:
            self.assertAlmostEqual(w, weights[0], places=6)
        self.assertAlmostEqual(sum(out.values()), 0.7, places=6)

    def test_empty_scores(self):
        self.assertEqual(H.build_top_n_weights({}, 5, 0.7), {})


if __name__ == "__main__":
    unittest.main()
