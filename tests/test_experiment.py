"""Offline label-tail checks; no Qlib, network or model training is needed."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ftshare_qlib.experiment import validate_label_tail


class LabelTailTests(unittest.TestCase):
    @staticmethod
    def frame(values):
        days = pd.date_range("2026-12-25", periods=3, freq="B")
        index = pd.MultiIndex.from_product([["SH600000", "SZ000001"], days], names=["instrument", "datetime"])
        return pd.DataFrame({"LABEL0": values}, index=index), list(days)

    def test_timestamp_selection_and_complete_null_tail(self):
        labels, days = self.frame([0.1, np.nan, np.nan, -0.03, np.nan, np.nan])
        proof = validate_label_tail(labels, days)
        self.assertEqual([row["date"] for row in proof], ["2026-12-28", "2026-12-29"])
        self.assertEqual(proof, [{"date": "2026-12-28", "instrument_rows": 2, "non_null_labels": 0}, {"date": "2026-12-29", "instrument_rows": 2, "non_null_labels": 0}])

    def test_rejects_a_non_null_future_label(self):
        labels, days = self.frame([0.1, 0.02, np.nan, -0.03, 0.001, np.nan])
        with self.assertRaisesRegex(AssertionError, "NaN"):
            validate_label_tail(labels, days)

    def test_rejects_missing_expected_last_date(self):
        labels, days = self.frame([0.1, np.nan, np.nan, -0.03, np.nan, np.nan])
        with self.assertRaisesRegex(ValueError, "absent from labels"):
            validate_label_tail(labels, [days[1], pd.Timestamp("2027-01-04")])


if __name__ == "__main__":
    unittest.main()
