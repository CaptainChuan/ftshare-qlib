"""Offline integration tests for data split and real, tiny LightGBM fitting."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from ftshare_qlib.expansion.baseline import fit_candidate, label_tail_report


def panel(values):
    days = pd.date_range("2026-12-23", periods=4, freq="B")
    idx = pd.MultiIndex.from_product([["SH510300", "SZ159915"], days], names=["instrument", "datetime"])
    return pd.DataFrame({"future_return_5d": values}, index=idx)


def test_final_label_dates_contain_actual_rows_and_only_nans():
    result = label_tail_report(panel([0.01, 0.01, np.nan, np.nan, 0.02, 0.02, np.nan, np.nan]), "future_return_5d", 2)
    assert result == [{"date": "2026-12-25", "rows": 2, "non_null_labels": 0}, {"date": "2026-12-28", "rows": 2, "non_null_labels": 0}]


def test_rejects_non_null_label_in_tail():
    with pytest.raises(ValueError, match="future-label"):
        label_tail_report(panel([0.01, 0.01, np.nan, 0.1, 0.02, 0.02, np.nan, np.nan]), "future_return_5d", 2)


def test_real_model_training_split_and_artifacts(tmp_path):
    days = pd.date_range("2026-01-01", periods=120, freq="B")
    inst = ["SH510300", "SZ159915"]
    idx = pd.MultiIndex.from_product([inst, days], names=["instrument", "datetime"])
    n = len(days)
    seq = np.tile(np.arange(n, dtype=float), 2)
    a = np.repeat([0.0, 0.1], n)
    frame = pd.DataFrame({"future_return_5d": np.where(seq < n - 5, 0.002 * (seq + 5) + a, np.nan), "speed": seq, "level": a}, index=idx)
    report = fit_candidate(frame, {"train_end": days[79], "validation_end": days[99], "test_end": days[-1], "label_horizon": 5, "seed": 7}, tmp_path)
    assert report["status"] == "pass"
    assert report["train_rows"] == 160
    assert report["eval_rows"] == 40
    assert report["test_rows"] == 30
    assert report["actual_model"]["version"].startswith("4.")
    assert len(report["label_tail_report"]) == 5
    assert all(row["rows"] == 2 and row["non_null_labels"] == 0 for row in report["label_tail_report"])
    proof = json.loads((tmp_path / "baseline_result.json").read_text(encoding="utf-8"))
    assert proof["metrics"]["validation"]["rows"] == 40
    assert proof["metrics"]["test"]["rows"] == 30
    assert (tmp_path / "lightgbm_model.txt").stat().st_size > 100


def test_warmup_nan_is_filtered_without_erasing_observed_data(tmp_path):
    days = pd.date_range("2026-01-01", periods=80, freq="B")
    idx = pd.MultiIndex.from_product([["SH510300", "SZ159915"], days], names=["instrument", "datetime"])
    seq = np.tile(np.arange(len(days), dtype=float), 2)
    panel = pd.DataFrame({"future_return_5d": np.where(seq < len(days) - 5, seq * 0.001, np.nan), "warmup": seq, "level": seq + 1}, index=idx)
    panel.loc[idx[:2], "warmup"] = np.nan
    panel.loc[idx[80:82], "warmup"] = np.nan
    result = fit_candidate(panel, {"train_end": days[39], "validation_end": days[59], "test_end": days[-1], "label_horizon": 5}, tmp_path)
    assert result["status"] == "pass"
    assert result["train_rows"] == 76
    assert result["eval_rows"] == 40
    assert result["test_rows"] == 30
    assert panel["warmup"].isna().sum() == 4


def test_explicit_infinity_is_still_rejected(tmp_path):
    days = pd.date_range("2026-01-01", periods=80, freq="B")
    idx = pd.MultiIndex.from_product([["SH510300", "SZ159915"], days], names=["instrument", "datetime"])
    seq = np.tile(np.arange(len(days), dtype=float), 2)
    panel = pd.DataFrame({"future_return_5d": np.where(seq < len(days) - 5, seq * 0.001, np.nan), "warmup": np.inf, "level": seq + 1}, index=idx)
    with pytest.raises(ValueError, match="Infinite"):
        fit_candidate(panel, {"train_end": days[39], "validation_end": days[59], "test_end": days[-1], "label_horizon": 5}, tmp_path)
