from __future__ import annotations

import json
import math
import socket
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


from ftshare_qlib.expansion.features import (
    MINUTE_DEFINITIONS,
    build_day_features,
    build_feature_panel,
    build_minute_features,
)


def daily_frame(
    closes: list[float] | np.ndarray,
    *,
    symbol: str = "510300.SH",
    start: str = "2024-01-01",
    normalise: bool = False,
) -> pd.DataFrame:
    """Readable OHLC fixture; Qlib close is deliberately different if requested."""
    closes = np.asarray(closes, dtype="float64")
    dates = pd.bdate_range(start, periods=len(closes))
    raw_close = closes
    raw_open = closes + 0.5
    raw_high = closes + 1.0
    raw_low = np.maximum(closes - 0.5, 0.1)
    raw_volume = 100.0 + np.arange(len(closes)) * 100.0
    turnover = 100.0 * (np.arange(len(closes)) + 1.0)
    factor = np.full(len(closes), 0.1) if normalise else np.ones(len(closes))
    return pd.DataFrame({
        "symbol": symbol,
        "date": dates,
        "raw_open": raw_open,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "raw_close": raw_close,
        "open": raw_open * factor,
        "high": raw_high * factor,
        "low": raw_low * factor,
        "close": raw_close * factor,
        "raw_volume": raw_volume,
        "volume": raw_volume / factor,
        "turnover": turnover,
        "money": turnover,
        "factor": factor,
        "vwap": turnover / raw_volume * factor,
        "fictitious_bid_price_1": 999999.0,
    })


def minute_fixture() -> pd.DataFrame:
    current_day = [
        ("2024-01-02 10:30", 100.0, 103.0, 99.0, 102.0, 10.0, 1020.0),
        ("2024-01-02 11:30", 102.0, 103.0, 100.0, 101.0, 20.0, 2020.0),
        ("2024-01-02 14:00", 101.0, 104.0, 100.0, 103.0, 30.0, 3030.0),
        ("2024-01-02 15:00", 103.0, 105.0, 102.0, 104.0, 40.0, 4120.0),
    ]
    # The preceding close 999 is intentionally incompatible with 102/100-1.
    # A cross-day first-bar return would therefore fail every hand calculation.
    rows = [("2024-01-01 15:00", 998.0, 1000.0, 900.0, 999.0, 1.0, 999.0), *current_day]
    result = []
    for timestamp, opened, high, low, close, volume, turnover in rows:
        local = pd.Timestamp(timestamp, tz="Asia/Shanghai")
        result.append({
            "symbol": "510300.SH",
            "ts_millis": int(local.timestamp() * 1000),
            "interval": 60,
            "open": opened,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "turnover": turnover,
            "bid_price1": 123456.0,
            "ask_volume1": 987654.0,
        })
    return pd.DataFrame(result)


class OfflineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        def blocked(*args, **kwargs):
            raise AssertionError("Network access is forbidden in offline feature tests")

        for target in ("connect", "connect_ex"):
            patch = mock.patch.object(socket.socket, target, new=blocked)
            patch.start()
            self.addCleanup(patch.stop)


class DayFeatureTests(OfflineTestCase):
    def test_hand_calculated_returns_risk_amount_and_invalid_values(self):
        closes = [float(value) for value in range(1, 61)] + [30.0]
        features = build_day_features({"510300.SH": daily_frame(closes)})
        rows = features.loc["SH510300"]

        # close positions 0, 5 and 20 are 1, 6 and 21 respectively.
        self.assertAlmostEqual(rows["ret_5"].iloc[5], 5.0, places=12)
        self.assertAlmostEqual(rows["ret_20"].iloc[20], 20.0, places=12)
        # The 61st close is 30 after a 60-bar maximum of 60.
        self.assertAlmostEqual(rows["ret_60"].iloc[60], 29.0, places=12)
        self.assertAlmostEqual(rows["drawdown60"].iloc[60], -0.5, places=12)
        self.assertAlmostEqual(rows["amount_log"].iloc[0], math.log(100.0), places=12)
        self.assertAlmostEqual(rows["intraday"].iloc[0], 1.0 / 1.5 - 1.0, places=12)

        # Last 20 one-bar returns contain 19 positive returns and one -0.5.
        close_array = np.asarray(closes)
        hand_returns = close_array[1:] / close_array[:-1] - 1.0
        last_twenty = hand_returns[-20:]
        self.assertAlmostEqual(rows["volatility20"].iloc[-1], np.std(last_twenty, ddof=1), places=12)
        self.assertAlmostEqual(rows["downside20"].iloc[-1], math.sqrt(0.5**2 / 20.0), places=12)
        self.assertFalse(rows["ret_1"].iloc[:19].isna().all())
        self.assertTrue(pd.isna(rows["volatility20"].iloc[18]))
        self.assertTrue(pd.isna(rows["drawdown60"].iloc[58]))
        self.assertTrue(rows["turnover_rate"].isna().all())
        self.assertFalse(features.attrs["l2_or_order_book_fields_used"])
        self.assertIn("raw_close/unit_nav-1", features.attrs["nav_pit_policy"]["premium"])

        invalid = daily_frame([10.0, 11.0, 12.0])
        invalid.loc[0, ["turnover", "money"]] = 0.0
        amount = build_day_features({"510300.SH": invalid}).loc["SH510300", "amount_log"]
        self.assertTrue(pd.isna(amount.iloc[0]), "log(0) is missing, not a manufactured zero")
        self.assertFalse((amount == 0).any())

    def test_nav_and_share_are_strictly_pit_and_premium_never_uses_qlib_close(self):
        daily = daily_frame([10.0, 11.0, 12.0, 13.0, 14.0], normalise=True)
        nav = pd.DataFrame([
            {"symbol": "510300.SH", "nav_date": "20240101", "publish_date": "20240101", "unit_nav": 10.0, "fund_share": 1000.0},
            {"symbol": "510300.SH", "nav_date": "20240102", "publish_date": None, "unit_nav": 999.0, "fund_share": 9999.0},
            {"symbol": "510300.SH", "nav_date": "20240103", "publish_date": "20240103", "unit_nav": 12.0, "fund_share": 2000.0},
        ])
        features = build_day_features({"510300.SH": daily}, nav).loc["SH510300"]

        # Jan 1 disclosure first becomes usable on Jan 2; Jan 3 disclosure on Jan 4.
        self.assertTrue(pd.isna(features["price_nav_premium"].iloc[0]))
        self.assertAlmostEqual(features["price_nav_premium"].iloc[1], 11.0 / 10.0 - 1.0, places=12)
        self.assertAlmostEqual(features["price_nav_premium"].iloc[2], 12.0 / 10.0 - 1.0, places=12)
        self.assertAlmostEqual(features["price_nav_premium"].iloc[3], 13.0 / 12.0 - 1.0, places=12)
        self.assertAlmostEqual(features["turnover_rate"].iloc[1], 200.0 / 1000.0, places=12)
        self.assertAlmostEqual(features["turnover_rate"].iloc[2], 300.0 / 1000.0, places=12)
        self.assertAlmostEqual(features["turnover_rate"].iloc[3], 400.0 / 2000.0, places=12)
        self.assertEqual(features["nav_publish_date"].iloc[1], pd.Timestamp("2024-01-01"))
        self.assertEqual(features["share_publish_date"].iloc[3], pd.Timestamp("2024-01-03"))
        self.assertNotAlmostEqual(features["price_nav_premium"].iloc[1], features["close"].iloc[1] / 10.0 - 1.0)
        self.assertIn("unused", features.attrs["nav_pit_policy"]["missing_publish_date"])
        self.assertTrue(features.attrs["quality"]["nav_share"]["trade_date_is_not_disclosure_proof"])
        self.assertEqual(features.attrs["quality"]["nav_share"]["nav_missing_publish_date_rows"], 1)
        self.assertIn("date-only", features.attrs["nav_pit_policy"]["date_only_limitation"])

    def test_missing_pit_fields_and_missing_raw_close_stay_unavailable(self):
        daily = daily_frame([10.0, 11.0, 12.0], normalise=True)
        without_publish = pd.DataFrame([
            {"symbol": "510300.SH", "nav_date": "20240101", "unit_nav": 10.0, "fund_share": 1000.0},
        ])
        features = build_day_features({"510300.SH": daily}, without_publish).loc["SH510300"]
        self.assertTrue(features["unit_nav"].isna().all())
        self.assertTrue(features["fund_share"].isna().all())
        self.assertTrue(features["price_nav_premium"].isna().all())
        self.assertTrue(features["turnover_rate"].isna().all())

        nav = pd.DataFrame([
            {"symbol": "510300.SH", "nav_date": "20240101", "publish_date": "20240101", "unit_nav": 10.0},
        ])
        daily.loc[1, "raw_close"] = np.nan
        premium = build_day_features({"510300.SH": daily}, nav).loc["SH510300", "price_nav_premium"]
        self.assertTrue(pd.isna(premium.iloc[1]), "normalised Qlib close must not replace raw_close")

    def test_sort_deduplicate_and_empty_daily_schema(self):
        original = daily_frame([12.0, 11.0, 10.0])
        shuffled = original.iloc[[2, 0, 1]].copy()
        duplicate = original.iloc[[1]].copy()
        duplicate[["raw_close", "close"]] = 99.0
        shuffled = pd.concat([shuffled, duplicate], ignore_index=True)
        features = build_day_features({"510300.SH": shuffled})
        rows = features.loc["SH510300"]
        self.assertTrue(rows.index.is_monotonic_increasing)
        self.assertEqual(rows["close"].iloc[1], 99.0)
        self.assertEqual(features.attrs["quality"]["duplicate_timestamps_removed_keep_last"], 1)
        empty = build_day_features({})
        self.assertTrue(empty.empty)
        self.assertEqual(empty.index.names, ["instrument", "datetime"])
        self.assertIn("price_nav_premium", empty.columns)


class MinuteFeatureTests(OfflineTestCase):
    def test_twelve_hand_calculated_intraday_aggregates_and_first_bar(self):
        features = build_minute_features(minute_fixture())
        self.assertEqual(len(MINUTE_DEFINITIONS), 12)
        row = features.loc[("SH510300", pd.Timestamp("2024-01-02"))]
        returns = np.array([0.02, 101.0 / 102.0 - 1.0, 103.0 / 101.0 - 1.0, 104.0 / 103.0 - 1.0])
        amounts = np.array([1020.0, 2020.0, 3030.0, 4120.0])

        self.assertAlmostEqual(row["minute_intraday_return"], 0.04, places=12)
        self.assertAlmostEqual(row["minute_realized_volatility"], np.sqrt(np.sum(returns**2)), places=12)
        self.assertAlmostEqual(row["minute_downside_volatility"], 1.0 / 102.0, places=12)
        self.assertAlmostEqual(row["minute_max_drawdown"], 101.0 / 102.0 - 1.0, places=12)
        self.assertAlmostEqual(row["minute_last_bar_return"], 104.0 / 103.0 - 1.0, places=12)
        # Session VWAP = 10190 / 100 = 101.9; deviation = 21/1019.
        self.assertAlmostEqual(row["minute_close_vwap_deviation"], 21.0 / 1019.0, places=12)
        # PM return 104/101-1 minus AM return 101/100-1 = 199/10100.
        self.assertAlmostEqual(row["minute_pm_am_return_difference"], 199.0 / 10100.0, places=12)
        self.assertAlmostEqual(row["minute_amount_hhi"], np.sum(amounts**2) / np.sum(amounts)**2, places=12)
        self.assertAlmostEqual(row["minute_amount_cv"], np.std(amounts, ddof=0) / np.mean(amounts), places=12)
        self.assertAlmostEqual(row["minute_amplitude"], 0.06, places=12)
        self.assertAlmostEqual(row["minute_close_location"], 5.0 / 6.0, places=12)
        self.assertAlmostEqual(row["minute_up_bar_ratio"], 0.75, places=12)
        self.assertEqual(row["bar_count"], 4)
        self.assertEqual(row["missing_bar_count"], 0)
        self.assertEqual(row["coverage"], 1.0)
        self.assertEqual(row["minute_quality_missing_count"], 0)
        self.assertFalse(any("bid" in column or "ask" in column for column in features.columns))
        self.assertFalse(features.attrs["l2_or_order_book_fields_used"])

        # If the previous close 999 had leaked into the first bar, RV would differ.
        cross_day_returns = returns.copy()
        cross_day_returns[0] = 102.0 / 999.0 - 1.0
        self.assertNotAlmostEqual(row["minute_realized_volatility"], np.sqrt(np.sum(cross_day_returns**2)), places=6)

    def test_missing_minutes_are_flagged_not_padded_and_empty_is_explicit(self):
        source = minute_fixture()
        current = source.iloc[1:].copy()
        missing_one = pd.concat([current.iloc[:2], current.iloc[3:]], ignore_index=True)
        features = build_minute_features(missing_one)
        self.assertEqual(len(features), 1, "no synthetic fourth session/bar may be introduced")
        row = features.iloc[0]
        self.assertEqual(row["bar_count"], 3)
        self.assertEqual(row["expected_bar_count"], 4)
        self.assertEqual(row["missing_bar_count"], 1)
        self.assertEqual(row["coverage"], 0.75)
        self.assertGreaterEqual(row["minute_quality_missing_count"], 1)

        one_bar = build_minute_features(current.iloc[:1])
        self.assertEqual(one_bar.iloc[0]["bar_count"], 1)
        self.assertAlmostEqual(one_bar.iloc[0]["minute_last_bar_return"], 0.02, places=12)
        self.assertTrue(pd.isna(one_bar.iloc[0]["minute_pm_am_return_difference"]))

        empty = build_minute_features(source.iloc[:0])
        self.assertTrue(empty.empty)
        self.assertEqual(empty.index.names, ["instrument", "datetime"])
        self.assertIn("coverage", empty.columns)
        self.assertEqual(empty.attrs["quality"]["output_sessions"], 0)


class FeaturePanelTests(OfflineTestCase):
    def test_outer_coverage_and_nonempty_tail_five_labels_for_each_instrument(self):
        dates = pd.bdate_range("2024-01-01", periods=8)
        day = build_day_features({
            "510300.SH": daily_frame(np.arange(10.0, 18.0)),
            "159915.SZ": daily_frame(np.arange(100.0, 108.0), symbol="159915.SZ"),
        })
        extra_day = dates[-1] + pd.offsets.BDay(1)
        minute_index = pd.MultiIndex.from_arrays(
            [["SH510300", "SH510300"], [dates[1], extra_day]],
            names=["instrument", "datetime"],
        )
        minute = pd.DataFrame({
            "minute_intraday_return": [0.01, 0.02],
            "bar_count": [4, 1],
            "coverage": [1.0, 0.25],
            "minute_quality_missing_count": [0, 1],
        }, index=minute_index)
        panel = build_feature_panel(day, minute)

        self.assertEqual(len(panel), 17)
        self.assertEqual(int(panel["day_minute"].sum()), 1)
        self.assertEqual(int(panel["day_only"].sum()), 15)
        self.assertEqual(int(panel["minute_only"].sum()), 1)
        self.assertEqual(set(panel["feature_coverage"]), {"day_minute", "day_only", "minute_only"})
        self.assertAlmostEqual(panel.loc[("SH510300", dates[0]), "return_5"], 15.0 / 10.0 - 1.0, places=12)
        self.assertAlmostEqual(panel.loc[("SZ159915", dates[0]), "return_5"], 105.0 / 100.0 - 1.0, places=12)
        self.assertEqual(panel["return_5"].notna().sum(), 6, "empty/all-NaN labels cannot count as a pass")
        for instrument in ("SH510300", "SZ159915"):
            day_rows = panel.loc[instrument]
            day_rows = day_rows.loc[day_rows["day_present"]]
            self.assertEqual(len(day_rows), 8)
            self.assertTrue(day_rows["return_5"].iloc[-5:].isna().all())
            self.assertTrue(day_rows["return_5"].iloc[:-5].notna().all())
        self.assertTrue(panel.attrs["label_policy"]["quality"]["verified_nonempty"])
        minute_only = panel.loc[("SH510300", extra_day)]
        self.assertTrue(minute_only["minute_only"])
        self.assertTrue(minute_only["day_missing"])
        self.assertTrue(pd.isna(minute_only["return_5"]))
        self.assertTrue(pd.isna(minute_only["close"]))
        self.assertTrue(pd.isna(minute_only["ret_1"]))
        self.assertTrue(panel.loc[panel["day_only"], "quality_missing"].all())
        self.assertTrue(panel.loc[panel["day_only"], "minute_intraday_return"].isna().all())
        json.dumps(panel.attrs, ensure_ascii=False)

    def test_empty_panel_does_not_verify_labels_and_horizon_is_general(self):
        day = build_day_features({"510300.SH": daily_frame([10.0, 11.0, 12.0, 13.0])})
        empty_minute = build_minute_features(pd.DataFrame())
        two = build_feature_panel(day, empty_minute, horizon=2)
        rows = two.loc["SH510300"]
        self.assertIn("return_2", rows.columns)
        self.assertNotIn("return_5", rows.columns)
        self.assertAlmostEqual(rows["return_2"].iloc[0], 12.0 / 10.0 - 1.0, places=12)
        self.assertTrue(rows["return_2"].iloc[-2:].isna().all())
        self.assertTrue(rows["return_2"].iloc[:-2].notna().all())

        empty = build_feature_panel(day.iloc[:0], empty_minute)
        self.assertTrue(empty.empty)
        self.assertFalse(empty.attrs["label_policy"]["quality"]["verified_nonempty"])
        with self.assertRaises(ValueError):
            build_feature_panel(day, empty_minute, horizon=0)


if __name__ == "__main__":
    unittest.main()
