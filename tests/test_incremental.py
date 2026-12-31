"""Synthetic numerical contracts for a strict forward-snapshot append."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ftshare_qlib.expansion.incremental import SnapshotRevisionError, extend_snapshot


def frame(dates, factor):
    raw_close = np.asarray([100.0, 110.0, 120.0][:len(dates)])
    raw_volume = raw_close * 20
    factor = np.full(len(dates), factor, dtype=float)
    result = pd.DataFrame({"symbol": "SH510300", "date": pd.to_datetime(dates), "raw_open": raw_close.copy(), "raw_high": raw_close + 2, "raw_low": raw_close - 1, "raw_close": raw_close, "raw_volume": raw_volume, "turnover": raw_close * raw_volume, "factor": factor})
    for field in ("open", "high", "low", "close"):
        result[field] = result["raw_" + field] * factor
    result["volume"] = raw_volume / factor
    result["money"] = result["turnover"]
    result["vwap"] = raw_close * factor
    result["change"] = result["raw_close"].pct_change(fill_method=None)
    return result


def test_append_rebases_factor_and_preserves_source_quantities():
    before = frame(["2026-12-23", "2026-12-24", "2026-12-25"], 0.1)
    addition = frame(["2026-12-25", "2026-12-28"], 0.5)
    addition["raw_close"] = [120.0, 130.0]
    addition["raw_open"] = [120.0, 130.0]
    addition["raw_high"] = [122.0, 132.0]
    addition["raw_low"] = [119.0, 129.0]
    addition["raw_volume"] = [2400.0, 2600.0]
    addition["turnover"] = addition["raw_close"] * addition["raw_volume"]
    addition["money"] = addition["turnover"]
    for field in ("open", "high", "low", "close"):
        addition[field] = addition["raw_" + field] * 0.5
    addition["volume"] = addition["raw_volume"] / 0.5
    addition["vwap"] = addition["raw_close"] * 0.5
    result = extend_snapshot(before, addition, "2026-12-25")
    assert result.factor_scale == pytest.approx(0.2)
    assert result.appended_rows == 1
    assert result.provider_rebuild_required
    assert result.frame["close"].tolist() == pytest.approx([10.0, 11.0, 12.0, 13.0])
    assert result.frame["raw_close"].tolist() == [100, 110, 120, 130]
    assert result.frame["raw_volume"].tolist() == [2000, 2200, 2400, 2600]
    assert result.frame["money"].iloc[-1] == pytest.approx(130 * 2600)
    assert result.frame["change"].iloc[-1] == pytest.approx(130 / 120 - 1)


def test_overlap_revision_and_factor_switch_are_rejected_without_mutation():
    base = frame(["2026-12-23", "2026-12-24", "2026-12-25"], 0.1)
    next_frame = frame(["2026-12-25", "2026-12-28"], 0.5)
    next_frame["raw_close"] = [120.01, 130.0]
    before = base.copy()
    with pytest.raises(SnapshotRevisionError, match="Raw price revision"):
        extend_snapshot(base, next_frame, "2026-12-25")
    pd.testing.assert_frame_equal(base, before)
    next_valid = frame(["2026-12-24", "2026-12-25", "2026-12-28"], 0.5)
    next_valid["raw_close"] = [110.0, 120.0, 130.0]
    next_valid["raw_open"] = [110.0, 120.0, 130.0]
    next_valid["raw_high"] = [112.0, 122.0, 132.0]
    next_valid["raw_low"] = [109.0, 119.0, 129.0]
    next_valid["raw_volume"] = [2200.0, 2400.0, 2600.0]
    next_valid["turnover"] = next_valid["raw_close"] * next_valid["raw_volume"]
    next_valid["money"] = next_valid["turnover"]
    for field in ("open", "high", "low", "close"):
        next_valid[field] = next_valid["raw_" + field] * 0.5
    next_valid["volume"] = next_valid["raw_volume"] / 0.5
    next_valid["vwap"] = next_valid["raw_close"] * 0.5
    changed = base.copy()
    changed.loc[changed["date"] == pd.Timestamp("2026-12-25"), "factor"] = 0.125
    for field in ("open", "high", "low", "close"):
        changed.loc[changed["date"] == pd.Timestamp("2026-12-25"), field] *= 1.25
    changed.loc[changed["date"] == pd.Timestamp("2026-12-25"), "volume"] /= 1.25
    changed.loc[changed["date"] == pd.Timestamp("2026-12-25"), "vwap"] *= 1.25
    with pytest.raises(SnapshotRevisionError, match="full fresh snapshot"):
        extend_snapshot(changed, next_valid, "2026-12-25")
