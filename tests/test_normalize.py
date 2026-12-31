from __future__ import annotations

import copy
import json
import socket
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


from ftshare_qlib import FEATURE_FIELDS, PRICE_FIELDS
from ftshare_qlib.client import ms
from ftshare_qlib.normalize import factor_table, normalize_bars, normalize_symbol


START = "2024-01-02"
END = "2024-01-06"
DAYS = list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-06"]))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def bar_rows(symbol: str = "600000.SH") -> list[dict]:
    # Hand-calculated base case. In particular, 25.60 is the pre-dividend close.
    values = [
        ("2024-01-02", 25.0, 26.0, 24.5, 25.6, 20_000.0, 512_000.0),
        ("2024-01-03", 19.8, 20.5, 19.5, 20.0, 30_000.0, 600_000.0),
        ("2024-01-06", 21.5, 22.5, 21.0, 22.0, 40_000.0, 880_000.0),
    ]
    code = symbol.split(".")[0]
    suffix = symbol.rsplit(".", 1)[-1]
    return [
        {
            "symbol": f"{code}.{suffix}",
            "trade_code": f"{code}.{suffix}",
            "ts_millis": ms(day),
            "open": opened,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "turnover": turnover,
        }
        for day, opened, high, low, close, volume, turnover in values
    ]


def factor_rows() -> list[dict]:
    # ex_adj_factor is deliberately unrelated: only daily adj_factor may be composed.
    return [
        {"trade_date": "20240102", "adj_factor": 1.0, "ex_adj_factor": 999.0},
        {"trade_date": "20240103", "adj_factor": 1.28, "ex_adj_factor": 888.0},
        {"trade_date": "20240106", "adj_factor": 1.10, "ex_adj_factor": 777.0},
    ]


def sample_factors() -> pd.DataFrame:
    return factor_table(factor_rows())


def normalize(rows: list[dict] | None = None, factors: pd.DataFrame | None = None, calendar=None):
    return normalize_bars(
        copy.deepcopy(bar_rows() if rows is None else rows),
        sample_factors() if factors is None else factors,
        DAYS.copy() if calendar is None else calendar,
        START,
        END,
    )


class OfflineTestCase(unittest.TestCase):
    """Every test in this module is forbidden from opening a network connection."""

    def setUp(self) -> None:
        def blocked(*args, **kwargs):
            raise AssertionError("Network access is forbidden in offline contract tests")

        patches = [
            mock.patch.object(socket.socket, "connect", new=blocked),
            mock.patch.object(socket.socket, "connect_ex", new=blocked),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)


class NormalizeContractTests(OfflineTestCase):
    def test_hand_calculated_factor_price_volume_money_and_raw_restoration(self):
        frame, report = normalize()

        # A_t = 1, 1*1.28, 1*1.28*1.10 = 1, 1.28, 1.408.
        # first anchor = A_0 * raw_close_0 = 25.60.
        # Qlib factor = A_t / 25.60 = 0.0390625, 0.05, 0.055.
        np.testing.assert_allclose(frame["A_t"], [1.0, 1.28, 1.408], rtol=0, atol=1e-12)
        np.testing.assert_allclose(frame["factor"], [0.0390625, 0.05, 0.055], rtol=0, atol=1e-12)
        np.testing.assert_allclose(frame["close"], [1.0, 1.0, 1.21], rtol=0, atol=1e-12)
        np.testing.assert_allclose(frame["open"], [0.9765625, 0.99, 1.1825], rtol=0, atol=1e-12)
        np.testing.assert_allclose(frame["high"], [1.015625, 1.025, 1.2375], rtol=0, atol=1e-12)
        np.testing.assert_allclose(frame["low"], [0.95703125, 0.975, 1.155], rtol=0, atol=1e-12)
        np.testing.assert_allclose(frame["vwap"], [1.0, 1.0, 1.21], rtol=0, atol=1e-12)

        # Qlib volume = raw shares / factor. Money remains actual traded yuan.
        np.testing.assert_allclose(
            frame["volume"],
            [512_000.0, 600_000.0, 727_272.7272727273],
            rtol=0,
            atol=1e-7,
        )
        np.testing.assert_array_equal(frame["money"], [512_000.0, 600_000.0, 880_000.0])
        np.testing.assert_allclose(
            frame["money"],
            frame["volume"] * frame["vwap"],
            rtol=0,
            atol=1e-6,
        )

        # Qlib factor = adjusted/raw, so every original OHLC value is recoverable.
        for field in PRICE_FIELDS:
            np.testing.assert_allclose(
                frame[field] / frame["factor"],
                frame[f"raw_{field}"],
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_allclose(frame[field] / frame[f"raw_{field}"], frame["factor"], rtol=0, atol=1e-12)

        self.assertTrue(pd.isna(frame.loc[0, "change"]))
        np.testing.assert_allclose(frame.loc[1:, "change"], [-0.21875, 0.10], rtol=0, atol=1e-12)
        self.assertEqual(report["bars"], 3)
        self.assertEqual(report["valid_bars"], 3)
        self.assertEqual(report["first_raw_close"], 25.6)
        self.assertFalse(report["ex_adj_factor_used"])
        self.assertEqual(report["money_unit"], "source traded yuan (unadjusted)")

    def test_zero_volume_suspension_is_nan_not_zero_and_does_not_reset_cumprod(self):
        rows = bar_rows()
        rows[1]["volume"] = 0.0
        rows[1]["turnover"] = 0.0
        frame, report = normalize(rows)

        for field in (*FEATURE_FIELDS, "A_t"):
            self.assertTrue(pd.isna(frame.loc[1, field]), f"suspended {field} must be NaN")
        self.assertEqual(frame.loc[1, "raw_volume"], 0.0)
        self.assertEqual(frame.loc[1, "raw_close"], 20.0)
        self.assertEqual(frame.loc[2, "factor"], 0.055)
        self.assertEqual(frame.loc[2, "close"], 1.21)
        self.assertEqual(report["valid_bars"], 2)
        self.assertEqual(report["suspended_or_zero_volume_bars"], 1)

    def test_duplicate_trade_date_is_rejected(self):
        rows = bar_rows()
        rows[1] = copy.deepcopy(rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate trading dates"):
            normalize(rows)

    def test_missing_factor_date_is_rejected(self):
        factors = sample_factors().drop(DAYS[1])
        with self.assertRaisesRegex(ValueError, "Missing factor records"):
            normalize(factors=factors)

    def test_missing_or_nan_adj_factor_is_rejected_not_defaulted_to_one(self):
        without_column = [{key: value for key, value in row.items() if key != "adj_factor"} for row in factor_rows()]
        with self.subTest(case="adj_factor column absent"):
            with self.assertRaises(ValueError):
                factor_table(without_column)

        with_null = factor_rows()
        with_null[1]["adj_factor"] = None
        with self.subTest(case="adj_factor value null"):
            with self.assertRaises(ValueError):
                factor_table(with_null)

    def test_mixed_symbols_in_one_stock_batch_are_rejected(self):
        rows = bar_rows()
        rows[1]["symbol"] = "000001.SZ"
        rows[1]["trade_code"] = "000001.SZ"
        with self.assertRaisesRegex(ValueError, "symbol|stock"):
            normalize(rows)

    def test_invalid_symbols_are_rejected(self):
        for bad in ("BJ920001", "600000", "600000.SS", "SH60000"):
            with self.subTest(symbol=bad), self.assertRaises(ValueError):
                normalize_symbol(bad)
        self.assertEqual(normalize_symbol("600000.XSHG"), "SH600000")
        self.assertEqual(normalize_symbol("000001.SZ"), "SZ000001")

    def test_ohlc_outside_high_low_envelope_is_rejected(self):
        high_below_low = bar_rows()
        high_below_low[1]["high"] = 19.0
        high_below_low[1]["low"] = 21.0
        with self.subTest(case="high below low"), self.assertRaisesRegex(ValueError, "high|OHLC"):
            normalize(high_below_low)

        open_above_high = bar_rows()
        open_above_high[1]["open"] = 27.0
        with self.subTest(case="open above high"), self.assertRaisesRegex(ValueError, "OHLC|outside"):
            normalize(open_above_high)

    def test_nonpositive_ohlc_is_invalid_not_silently_marked_suspended(self):
        rows = bar_rows()
        rows[1]["open"] = 0.0
        with self.assertRaisesRegex(ValueError, "OHLC|positive|price"):
            normalize(rows)

    def test_bar_on_non_exchange_day_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-exchange"):
            normalize(calendar=[DAYS[0], DAYS[2]])

    def test_missing_exchange_day_is_blocked_instead_of_silently_dropped(self):
        rows = bar_rows()
        del rows[1]
        with self.assertRaisesRegex(ValueError, "exchange|calendar|trading"):
            normalize(rows)


if __name__ == "__main__":
    unittest.main()
