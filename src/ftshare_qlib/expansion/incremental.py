"""Strict incremental-window anchoring; never corrupt an existing Qlib snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


PRICE = ("open", "high", "low", "close")
REQUIRED = {"symbol", "date", "raw_open", "raw_high", "raw_low", "raw_close", "raw_volume", "turnover", "factor", "money", "vwap", "volume", *PRICE}


class SnapshotRevisionError(ValueError):
    """The overlap cannot prove compatibility with the previous full snapshot."""


@dataclass
class AnchorResult:
    frame: pd.DataFrame
    overlap_date: str
    factor_scale: float
    appended_rows: int
    provider_rebuild_required: bool
    notes: dict[str, Any]


def _dates(frame: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.dt.tz is not None:
        raise SnapshotRevisionError("Convert to naive exchange-local dates before merging")
    return dates.dt.normalize()


def extend_snapshot(previous: pd.DataFrame, addition: pd.DataFrame, overlap_date: Any) -> AnchorResult:
    """Rebase a new partial window onto a previous Qlib frame, or refuse the append.

    A later official dump is still performed over the entire merged data. This
    helper never replaces files nor performs a bare Qlib dump_update.
    """
    missing = sorted({name for name in REQUIRED if name not in previous.columns or name not in addition.columns})
    if missing:
        raise SnapshotRevisionError(f"Missing append fields: {missing}")
    old = previous.copy()
    new = addition.copy()
    old["date"], new["date"] = _dates(old), _dates(new)
    if old["date"].duplicated().any() or new["date"].duplicated().any():
        raise SnapshotRevisionError("Duplicate security-date within an append window")
    if old.empty or new.empty:
        raise SnapshotRevisionError("Both the full snapshot and an overlap window must have rows")
    symbol = str(old["symbol"].iloc[0])
    if set(old["symbol"]) != {symbol} or set(new["symbol"]) != {symbol}:
        raise SnapshotRevisionError("Incremental append accepts one aligned instrument at a time")
    day = pd.Timestamp(overlap_date).normalize()
    if old["date"].max() != day:
        raise SnapshotRevisionError("Overlap must exactly match the previous snapshot's last date")
    if day not in set(new["date"]):
        raise SnapshotRevisionError("Fresh partial window does not contain required overlap date")
    before = old.set_index("date").loc[day]
    current = new.set_index("date").loc[day]
    for field in ["raw_open", "raw_high", "raw_low", "raw_close"]:
        if not np.isclose(before[field], current[field], rtol=0, atol=1e-8, equal_nan=True):
            raise SnapshotRevisionError(f"Raw price revision at overlap {day.date()}: {field}")
    if not np.isclose(before["raw_volume"], current["raw_volume"], rtol=0, atol=0, equal_nan=True):
        raise SnapshotRevisionError("Volume revision at overlap date")
    for field in ("turnover", "money"):
        if not np.isclose(before[field], current[field], rtol=1e-12, atol=1e-5, equal_nan=True):
            raise SnapshotRevisionError(f"Turnover revision at overlap date: {field}")
    if not np.isfinite(current["factor"]) or current["factor"] <= 0 or not np.isfinite(before["factor"]) or before["factor"] <= 0:
        raise SnapshotRevisionError("Invalid anchor factor at overlap date")
    scale = float(before["factor"] / current["factor"])
    if not np.isfinite(scale) or scale <= 0:
        raise SnapshotRevisionError("Invalid normalization scale")
    overlap_days = sorted(set(old["date"]) & set(new["date"]))
    if not overlap_days:
        raise SnapshotRevisionError("No actual overlap to validate")
    ratios = []
    for common in overlap_days:
        a, b = old.set_index("date").loc[common], new.set_index("date").loc[common]
        if not np.isfinite(b["factor"]) or b["factor"] <= 0:
            raise SnapshotRevisionError("Invalid partial factor in overlap window")
        ratios.append(float(a["factor"] / b["factor"]))
    if not np.allclose(ratios, scale, rtol=1e-8, atol=1e-9):
        raise SnapshotRevisionError("Factor ratio is not stable across overlap; require a full fresh snapshot")
    # Validate the source identity again through scaled forward prices, not just
    # the endpoint. If the API's forward snapshot semantic differs unexpectedly,
    # the sliced window must not silently become a new adjusted series.
    scaled = new.copy()
    scaled["factor"] = scaled["factor"] * scale
    for field in PRICE:
        scaled[field] = scaled["raw_" + field] * scaled["factor"]
    scaled["volume"] = scaled["raw_volume"] / scaled["factor"]
    scaled["money"] = scaled["turnover"]
    scaled["vwap"] = (scaled["turnover"] / scaled["raw_volume"]) * scaled["factor"]
    for field in PRICE:
        if not np.isclose(scaled.set_index("date").loc[day, field], before[field], rtol=1e-8, atol=1e-8, equal_nan=True):
            raise SnapshotRevisionError("Rebased forward price does not join the previous snapshot")
    combined = pd.concat([old, scaled.loc[scaled["date"] > day]], ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)
    if not combined["date"].is_monotonic_increasing:
        raise SnapshotRevisionError("Append produced non-monotonic trading dates")
    if combined.loc[combined["date"] > day, "raw_volume"].eq(0).any():
        # Zero-volume rows stay NaN instead of becoming apparent executable bars.
        mask = combined["raw_volume"].eq(0)
        for field in [*PRICE, "volume", "vwap", "money", "factor"]:
            combined.loc[mask, field] = np.nan
    combined["change"] = combined["raw_close"].pct_change(fill_method=None)
    nonpositive = ~np.isfinite(combined["raw_volume"]) | (combined["raw_volume"] <= 0)
    for field in [*PRICE, "volume", "vwap", "money", "factor"]:
        combined.loc[nonpositive, field] = np.nan
    count = int((combined["date"] > day).sum())
    return AnchorResult(
        frame=combined, overlap_date=str(day.date()), factor_scale=scale,
        appended_rows=count, provider_rebuild_required=True,
        notes={"previous_rows": len(old), "overlap_record_count": int(len(ratios)), "adjustment_mode": "controlled_forward_anchor", "as_of_field": "Both batches have an explicit request fetched_at; new overlap fetched after old provider"},
    )
