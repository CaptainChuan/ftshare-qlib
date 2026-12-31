"""Independent Qlib readback and diagnostics; never treats a successful import as data validity."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import FEATURE_FIELDS
from .io import atomic_json, scan_secret

FIELDS = "open,high,low,close,volume,factor,money,vwap,change".split(",")


def readback(staging: Path, provider: Path, out: Path) -> dict:
    report = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(provider), region=REG_CN, expression_cache=None, dataset_cache=None)
    cal = np.asarray(D.calendar(freq="day"))
    actual = {x.upper() for x in D.list_instruments(D.instruments("all"), as_list=True, freq="day")}
    expected = set(report["universe"])
    if actual != expected:
        raise AssertionError(f"Provider universe mismatch: {actual ^ expected}")
    if len(cal) != report["calendar"]["days"]:
        raise AssertionError("Provider calendar length differs from exchange calendar")

    dfs = D.features(sorted(actual), ["$" + f for f in FIELDS], freq="day", disk_cache=False)
    rows, worst = [], 0.0
    for symbol in sorted(actual):
        src = pd.read_parquet(staging / f"{symbol.lower()}.parquet")
        src.index = src.index.set_names("instrument")
        ql = dfs.loc[symbol]
        # Verify every trade bar, not just one pretty screenshot.
        joined = src.set_index("date").join(ql, how="inner", lsuffix="_src")
        if len(joined) != len(src):
            raise AssertionError(f"Readback row count mismatch for {symbol}: {len(joined)} vs {len(src)}")
        for field in ["open", "high", "low", "close"]:
            if not np.allclose(joined[field].to_numpy(), joined["$" + field].to_numpy(), rtol=0.00012, atol=0.003, equal_nan=True):
                raise AssertionError(f"Qlib readback {field} differs from staging for {symbol}")
            reconstructed = joined["$" + field] / joined["$factor"]
            error = np.abs(reconstructed - joined["raw_" + field]).to_numpy()
            valid = np.isfinite(error)
            if not np.allclose(error[valid], 0, atol=0.006, rtol=0):
                raise AssertionError(f"Raw price identity failed {field} for {symbol}; max error {np.nanmax(error)}")
            if valid.any():
                worst = max(worst, float(error[valid].max()))
        for field in ["money", "volume", "factor", "vwap", "change"]:
            if not np.allclose(joined[field], joined["$" + field], rtol=0.001, atol=0.000001, equal_nan=True):
                raise AssertionError(f"Qlib {field} does not round-trip for {symbol}")
        sample_idx = sorted({0, len(src) - 1, max(0, len(src) - 19)}) if len(src) > 20 else list(range(len(src)))
        for i in sample_idx:
            row = src.iloc[i]
            close = float(joined.loc[row["date"], "$close"])
            factor = float(row["factor"])
            rows.append({"symbol": symbol, "date": str(row["date"].date()), "raw_close": float(row["raw_close"]),
                         "qlib_close": close, "qlib_close_minus_raw_times_factor": close - float(row["raw_close"]) * factor,
                         "factor": factor, "volume_shares_source": float(row["raw_volume"]),
                         "traded_yuan": float(row["money"])})
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "golden_readback.csv", index=False, encoding="utf-8-sig")
    return {"status": "pass", "provider_uri": str(provider), "qlib_version": getattr(qlib, "__version__", None),
            "calendar_days": len(cal), "instruments": len(actual), "verified_price_bars": int(sum(len(pd.read_parquet(staging / f"{s.lower()}.parquet", columns=["date"])) for s in actual)),
            "fields": FIELDS, "raw_close_reconstruction": "close / factor = raw_close", "max_reconstruction_abs_error_yuan": worst,
            "universe_kind": report["universe_kind"], "order_execution_or_backtest_performed": False}


def official_health(provider: Path, out: Path) -> dict:
    """Run the pinned official health script, retaining NaNs as diagnostics rather than zero fill."""
    from .pipeline import get_pinned_script_dir

    path = get_pinned_script_dir() / "check_data_health.py"
    spec = __import__("importlib").util.spec_from_file_location("pinned_health_" + str(path.stat().st_mtime_ns), path)
    module = __import__("importlib").util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checker = module.DataHealthChecker(qlib_dir=str(provider))
    frames = {}
    official_methods = ["check_missing_data", "check_large_step_changes", "check_required_columns", "check_missing_factor"]
    for name in official_methods:
        result = getattr(checker, name)()
        # The official DataFrame stores the affected instrument in its index.
        # Convert the index to a named column; `records` alone would drop it.
        frames[name] = json.loads(result.reset_index().to_json(orient="records", force_ascii=False)) if result is not None else []
    bad_case_dirs = [p.name for p in (provider / "features").iterdir() if p.is_dir() and p.name != p.name.lower()]
    flat_rows = sum(len(v) for v in frames.values())
    if frames["check_missing_factor"] or frames["check_required_columns"] or bad_case_dirs:
        raise AssertionError("Failed structural checks from official health script")
    notes = "NaN is allowed for pre-history and no-trade observations; never replace those bars with zero. Large-step changes need raw OHLC and adjustment-event review, not automatic deletion."
    result = {"script_version": "0.9.7", "outcome": "pass_with_diagnostics" if flat_rows else "pass",
              "structural_checks": "pass", "diagnostic_findings": frames, "interpretation": notes,
              "official_methods": official_methods,
              "adapter_check_features_dir_lowercase": {"status": "pass" if not bad_case_dirs else "fail", "violations": bad_case_dirs},
              "health_script_does_not_verify": ["adjustment direction", "PIT membership", "incremental continuity", "survivorship"]}
    atomic_json(out / "official_health.json", result)
    return result
