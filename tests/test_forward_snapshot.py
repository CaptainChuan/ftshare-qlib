"""Contract tests for raw + forward observed adjustment. All cases are offline."""
from pathlib import Path
import copy
import unittest

import numpy as np

from ftshare_qlib.client import ms
from ftshare_qlib.normalize import factor_table, normalize_bars
from test_normalize import DAYS, START, END, bar_rows, sample_factors


class ForwardSnapshotMathTests(unittest.TestCase):
    def test_observed_raw_and_forward_close_round_trips(self):
        raw = bar_rows()
        forward = [
            {**row, "close": value, "open": value, "high": value, "low": value}
            for row, value in zip(bar_rows(), [19.5, 20.0, 21.0])
        ]
        table, report = normalize_bars(raw, sample_factors(), DAYS.copy(), START, END,
                                       adjustment_mode="forward_snapshot", forward_rows=forward)
        # Expected values are chosen before running the implementation:
        # forward is normalized by 19.5; factor = (forward / 19.5) / raw_close.
        expected = [1.0, 20.0 / 19.5, 21.0 / 19.5]
        np.testing.assert_allclose(table["close"], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(table["factor"], table["close"] / table["raw_close"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(table["close"] / table["factor"], table["raw_close"], rtol=0, atol=1e-12)
        for name in ("open", "high", "low", "close"):
            np.testing.assert_allclose(table[name] / table["factor"], table["raw_" + name], rtol=0, atol=1e-12)
        self.assertEqual(report["adjustment_mode"], "forward_snapshot")
        self.assertTrue(report["forward_samples_cover_all_raw_bars"])

    def test_missing_forward_day_is_rejected_not_interpolated(self):
        with self.assertRaisesRegex(ValueError, "adjusted-price observation|Not every"):
            normalize_bars(bar_rows(), sample_factors(), DAYS.copy(), START, END,
                           adjustment_mode="forward_snapshot", forward_rows=bar_rows()[:-1])

    def test_no_forward_input_fails_for_this_explicit_mode(self):
        with self.assertRaisesRegex(ValueError, "requires real FtShare forward bars"):
            normalize_bars(bar_rows(), sample_factors(), DAYS.copy(), START, END,
                           adjustment_mode="forward_snapshot", forward_rows=None)

    def test_invalid_forward_price_is_rejected(self):
        forward = copy.deepcopy(bar_rows())
        forward[1]["close"] = -1
        with self.assertRaisesRegex(ValueError, "forward prices"):
            normalize_bars(bar_rows(), sample_factors(), DAYS.copy(), START, END,
                           adjustment_mode="forward_snapshot", forward_rows=forward)

    def test_daily_formula_mode_remains_explicit(self):
        table, report = normalize_bars(bar_rows(), sample_factors(), DAYS.copy(), START, END,
                                       adjustment_mode="daily_factors")
        np.testing.assert_allclose(table["close"], [1, 1, 1.21], rtol=0, atol=1e-12)
        self.assertEqual(report["adjustment_mode"], "daily_factors")


if __name__ == "__main__":
    unittest.main()
