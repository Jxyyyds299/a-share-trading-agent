# -*- coding: utf-8 -*-
"""agent.py 中三个 DataFrame 处理函数的单元测试（使用 .venv 内 pandas）。"""
from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

SUBMISSION = Path(__file__).resolve().parent.parent / "submission"
sys.path.insert(0, str(SUBMISSION))

import pandas as pd  # noqa: E402
import agent as A  # noqa: E402


class TestLastClosedSession(unittest.TestCase):
    def test_picks_latest_open_sse_day(self):
        cal = pd.DataFrame({
            "exchange": ["SSE", "SZSE", "SSE", "SSE", "SSE"],
            "cal_date": [
                date(2026, 11, 17), date(2026, 11, 18),
                date(2026, 11, 18), date(2026, 11, 19), date(2026, 11, 20)],
            "is_open": ["1", "1", "1", "0", "1"],
        })
        cutoff = date(2026, 11, 20)
        # 11-20 不早于 cutoff；19 日休市；最近开市为 18 日
        self.assertEqual(A._last_closed_session(cal, cutoff), date(2026, 11, 18))

    def test_ignores_future_and_closed(self):
        cal = pd.DataFrame({
            "exchange": ["SSE", "SSE"],
            "cal_date": [date(2026, 11, 19), date(2026, 11, 20)],
            "is_open": ["0", "1"],
        })
        self.assertIsNone(A._last_closed_session(cal, date(2026, 11, 19)))

    def test_non_dataframe_returns_none(self):
        self.assertIsNone(A._last_closed_session(None, date(2026, 11, 20)))


class TestInvestableSymbols(unittest.TestCase):
    def setUp(self):
        # 与平台/selfcheck 一致，日期列用 object dtype（python date / None），
        # 避免 datetime64 与 date 直接比较的类型问题。
        self.sec = pd.DataFrame({
            "symbol": ["600000", "300750", "600001", "600002", "600003"],
            "name": ["浦发银行", "宁德时代", "ST某某", "退市股", "次新股"],
            "listing_end_date": [
                None, None, None, date(2026, 10, 1), None],
            "listing_start_date": [
                date(2020, 1, 1), date(2020, 1, 1), date(2020, 1, 1),
                date(2020, 1, 1), date(2026, 11, 1)],
        })
        self.as_of = date(2026, 11, 20)

    def test_filter_combination(self):
        out = A._investable_symbols(self.sec, self.as_of)
        # 仅 600000 同时满足主板/非ST/未退市/上市满60天
        self.assertEqual(out, {"600000"})

    def test_non_dataframe_empty(self):
        self.assertEqual(A._investable_symbols(None, self.as_of), set())


class TestWindowCloses(unittest.TestCase):
    def test_group_tail_window(self):
        bars = pd.DataFrame({
            "symbol": ["600000"] * 4 + ["600001"] * 2,
            "close": [10.0, 11.0, 12.0, 13.0, 20.0, 21.0],
        })
        out = A._window_closes(bars, {"600000", "600001"}, window=3)
        self.assertEqual(out["600000"], [11.0, 12.0, 13.0])
        self.assertEqual(out["600001"], [20.0, 21.0])

    def test_drops_non_positive_and_short(self):
        bars = pd.DataFrame({
            "symbol": ["600000"] * 3 + ["600002"] * 2,
            "close": [10.0, 11.0, 12.0, 0.0, 21.0],
        })
        out = A._window_closes(bars, {"600000", "600002"}, window=3)
        self.assertIn("600000", out)
        # 600002 过滤 0 后只剩 1 个有效价，不参与
        self.assertNotIn("600002", out)

    def test_non_dataframe_empty(self):
        self.assertEqual(A._window_closes(None, set(), 3), {})


if __name__ == "__main__":
    unittest.main()
