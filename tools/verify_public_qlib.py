"""Run real Qlib dump/readback and Alpha158 using only synthetic observations."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


FIELDS = "open,high,low,close,volume,factor,money,vwap,change"


def make_synthetic_csv(root: Path) -> tuple[list[str], pd.DatetimeIndex]:
    root.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=260)
    symbols = ["SH600000", "SZ000001"]
    for number, symbol in enumerate(symbols, start=1):
        index = np.arange(len(dates), dtype=np.float64)
        close = 9.0 + number + index * 0.031 + 0.16 * np.sin(index / 7.0 + number)
        open_ = close * (1.0 + 0.002 * np.cos(index / 5.0))
        high = np.maximum(open_, close) + 0.09
        low = np.minimum(open_, close) - 0.09
        previous = np.r_[np.nan, close[:-1]]
        # Positive but nontrivial volume changes keep Log-volume/return
        # correlation (CORD*) defined instead of washing out every row.
        volume = 1_200_000 + 150_000 * np.sin(index / 3.0 + number) + 70_000 * np.cos(index / 5.0 + number / 3.0) + number * 12_000
        vwap = (open_ + high + low + close) / 4.0
        frame = pd.DataFrame({
            "symbol": symbol,
            "date": dates,
            "open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "factor": 1.0, "money": volume * vwap,
            "vwap": vwap, "change": close / previous - 1.0,
        })
        frame.to_csv(root / f"{symbol.lower()}.csv", index=False)
    return symbols, dates


def load_pinned_dump() -> Path:
    from ftshare_qlib.pipeline import get_pinned_script_dir
    return get_pinned_script_dir() / "dump_bin.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--skip-lightgbm", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    assert importlib.metadata.version("pyqlib") == "0.9.7"
    assert importlib.metadata.version("ftshare") == "1.0.25"
    import qlib
    assert qlib.__version__ == "0.9.7"
    for name in ("qlib.data._libs.rolling", "qlib.data._libs.expanding"):
        if importlib.util.find_spec(name) is None:
            raise AssertionError(f"missing native Qlib extension: {name}")

    source = work / "source"
    provider = work / "provider"
    symbols, dates = make_synthetic_csv(source)
    dump = load_pinned_dump()
    command = [
        sys.executable, str(dump), "dump_all", "--data_path", str(source),
        "--qlib_dir", str(provider), "--max_workers", "1", "--date_field_name", "date",
        "--symbol_field_name", "symbol", "--include_fields", FIELDS,
    ]
    completed = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=600)
    if completed.returncode:
        raise RuntimeError(f"real dump_all failed; stderr tail: {completed.stderr[-1500:]}")

    from qlib.constant import REG_CN
    from qlib.data import D
    qlib.init(provider_uri=str(provider), region=REG_CN, expression_cache=None, dataset_cache=None)
    calendar = pd.to_datetime(D.calendar(freq="day"))
    assert calendar.equals(dates), (calendar[[0, -1]], dates[[0, -1]])
    instruments = set(D.list_instruments(D.instruments("all"), as_list=True, freq="day"))
    assert instruments == set(symbols), instruments
    fields = FIELDS.split(",")
    actual = D.features(symbols, ["$" + item for item in fields], freq="day", disk_cache=False)
    checked = 0
    for symbol in symbols:
        expected = pd.read_csv(source / f"{symbol.lower()}.csv", parse_dates=["date"])
        observed = actual.loc[symbol, :]
        for field in fields:
            joined = expected.set_index("date")[field].to_frame("expected").join(observed[["$" + field]])
            assert len(joined) == len(expected), (symbol, field, len(joined))
            if not np.allclose(joined.expected, joined["$" + field], rtol=2e-6, atol=2e-6, equal_nan=True):
                raise AssertionError(f"readback differs for synthetic {symbol}/{field}")
        checked += len(expected)

    from ftshare_qlib.experiment import alpha158_smoke
    # Passing ``instruments`` and output directory is the installed package path,
    # not a source-checkout import or an online benchmark dataset.
    original_smoke = alpha158_smoke
    if args.skip_lightgbm:
        raise SystemExit("--skip-lightgbm is diagnostic only; it is not a passing CI check")
    alpha = original_smoke(provider, work / "alpha", instruments="all")
    summary = {
        "status": "pass", "pyqlib": qlib.__version__,
        "synthetic_bars_read_back": checked,
        "synthetic_instruments": len(symbols), "calendar_days": len(calendar),
        "fields": fields, "alpha158_columns": alpha["columns"],
        "alpha158_features_shape": list(alpha["features"]),
        "alpha158_labels_shape": list(alpha["labels"]),
        "native_extensions": ["rolling", "expanding"],
        "private_market_data_used": False,
        "ftshare_network_called": False,
        "full_upstream_75_jobs_run": False,
    }
    output = work / "public_qlib_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
