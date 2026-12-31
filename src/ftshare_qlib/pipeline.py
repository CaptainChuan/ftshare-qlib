"""Canonical artifacts, health gates and version-pinned Qlib export."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.resources
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import FEATURE_FIELDS, RAW_FIELDS, SCHEMA_VERSION
from .client import FtShareClient
from .io import atomic_bytes, atomic_json, sha256
from .normalize import normalize_bars, reconcile_forward, stage_all


def parquet_write(frame: pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    frame.to_parquet(tmp, engine="pyarrow", index=False, compression="zstd")
    tmp.replace(dest)


def canonical_columns() -> list[str]:
    """Qlib features plus the untouched source quantities used for readback."""
    return ["symbol", "date", *FEATURE_FIELDS, *RAW_FIELDS, "raw_volume", "turnover", "source_ts_ms", "A_t"]


def build_stage(raw_dir: Path, staging: Path, universe: list[str], start: str, end: str) -> dict:
    """One-file-per-symbol contract; any extra file will fail on the next build."""
    tables, reports, calendar, forward = stage_all(raw_dir, universe, start, end)
    if forward.get("pass") is False:
        raise ValueError(f"Forward price reconciliation failed: {forward}")
    staging.mkdir(parents=True, exist_ok=True)
    # Remove a stale one-stock file only when its target path is precisely inside staging.
    staging = staging.resolve()
    valid_names = {s.lower() + ".parquet" for s in universe}
    for path in staging.iterdir():
        if path.is_file() and path.suffix == ".parquet" and path.name not in valid_names:
            raise ValueError(f"Unexpected Parquet file would contaminate provider: {path.name}")
    files = []
    for symbol, tbl in tables.items():
        if tbl["symbol"].nunique() != 1 or tbl.loc[tbl["symbol"] == symbol, "date"].duplicated().any():
            raise ValueError(f"Symbol/date uniqueness failed: {symbol}")
        fields = canonical_columns()
        dest = staging / f"{symbol.lower()}.parquet"
        parquet_write(tbl[fields], dest)
        files.append({"symbol": symbol, "file": dest.name, "rows": len(tbl), "sha256": sha256(dest)})
    report = {"schema_version": SCHEMA_VERSION, "start_date": start, "end_date": end, "universe_kind": "explicit_static_demo_not_PIT_index",
              "universe": universe, "calendar": {"days": len(calendar), "first": str(calendar[0].date()), "last": str(calendar[-1].date()), "dates": [str(x.date()) for x in calendar], "source": "ft_v1_time_trading_calendar"},
              "symbols": reports, "files": files, "forward_reconciliation": forward,
              "qlib_fields": {"open_high_low_close": "raw price × factor", "factor": "adjusted price / raw price", "volume": "raw shares / factor", "money": "unadjusted traded yuan", "vwap": "(turnover yuan / raw shares) × factor", "change": "raw-close / prior raw-close - 1 (not an official pre_close field)"},
              "warnings": ["Static demo universe: not a historical index membership file", "Missing market dates are exchange-calendar dates, not automatically suspensions", "Rebuilt from scratch to avoid historical factor revisions; dump_update is not used"]}
    atomic_json(staging / "manifest.json", report)
    create_duckdb(staging, tables, calendar, universe)
    return report


def create_duckdb(staging: Path, tables: dict[str, pd.DataFrame], calendar: list[pd.Timestamp], universe: list[str]) -> None:
    target = (staging / "canonical.duckdb").resolve()
    assert target.parent == staging.resolve()
    tmp = staging / "canonical.duckdb.tmp"
    if tmp.exists():
        tmp.unlink()
    all_rows = pd.concat([v for v in tables.values()], ignore_index=True)
    with duckdb.connect(str(tmp)) as con:
        con.execute("CREATE TABLE daily AS SELECT * FROM all_rows")
        cdf = pd.DataFrame({"date": calendar})
        con.execute("CREATE TABLE trading_calendar AS SELECT * FROM cdf")
        idf = all_rows.groupby("symbol")["date"].agg(["min", "max"]).reset_index()
        idf.columns = ["symbol", "start_datetime", "end_datetime"]
        con.execute("CREATE TABLE instruments AS SELECT * FROM idf")
        con.execute("CREATE OR REPLACE VIEW daily_for_other_platforms AS SELECT symbol, date, open, high, low, close, volume, factor, money, vwap, change FROM daily")
        count = con.execute("SELECT count(*), count(DISTINCT symbol), min(date), max(date) FROM daily").fetchone()
        assert count[1] == len(universe), count
    tmp.replace(target)


def package_root() -> Path:
    """Locate the installed package without assuming a source checkout."""
    return Path(importlib.resources.files("ftshare_qlib"))


def get_pinned_script_dir(root: Path | None = None) -> Path:
    """Return the installed vendor scripts after verifying pinned provenance."""
    base = Path(root) if root is not None else package_root()
    path = base / "vendor" / "qlib-0.9.7" / "scripts"
    required = ["dump_bin.py", "check_data_health.py"]
    for name in required:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing pinned official Qlib script {name}; fetch exactly release 0.9.7")
    if not (path.parent / "LICENSE").is_file():
        raise FileNotFoundError("Missing pinned Qlib license in the installed package")
    upstream = json.loads((path.parent / "UPSTREAM.json").read_text(encoding="utf-8"))
    if upstream["version"] != "0.9.7":
        raise ValueError("Upstream Qlib version mismatch")
    for name in required:
        if sha256(path / name) != upstream["files"][name]["sha256"]:
            raise ValueError(f"Vendor hash differs from provenance for {name}")
    return path


def dump_qlib(staging: Path, target: Path, work: Path, workers: int = 2, *, package_root: Path | None = None) -> dict:
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    files = list(staging.glob("*.parquet"))
    expected = {x["file"] for x in manifest["files"]}
    if {x.name for x in files} != expected:
        raise ValueError("Staging manifest and Parquet file set differ")
    for row in manifest["files"]:
        p = staging / row["file"]
        df = pd.read_parquet(p, columns=["symbol", "date"])
        if row["symbol"].lower() != p.stem or df["date"].duplicated().any() or not (df["symbol"] == row["symbol"]).all():
            raise ValueError(f"Unsafe one-stock input: {p.name}")
        if df.shape[0] != row["rows"] or sha256(p) != row["sha256"]:
            raise ValueError(f"Manifest hash or rows does not match {p.name}")
    fields = "open,high,low,close,volume,factor,money,vwap,change"
    target = target.resolve()
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "_provider_building"
    if tmp.exists():
        shutil.rmtree(tmp)
    script = get_pinned_script_dir(package_root) / "dump_bin.py"
    cmd = [sys.executable, str(script), "dump_all", "--data_path", str(staging.resolve()), "--qlib_dir", str(tmp), "--max_workers", str(workers), "--date_field_name", "date", "--symbol_field_name", "symbol", "--file_suffix", ".parquet", "--include_fields", fields]
    run = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    log = "$ " + " ".join([str(x) for x in cmd[1:]]) + "\n" + run.stdout + "\n" + run.stderr
    atomic_bytes(work / "dump.log", log.encode("utf-8"))
    if run.returncode:
        raise RuntimeError(f"Qlib dump_all failed; read dump.log: {run.stderr[-1500:]}")
    cal_path = tmp / "calendars" / "day.txt"
    if not cal_path.exists():
        raise RuntimeError("Qlib did not emit calendars/day.txt")
    actual_cal = pd.to_datetime(pd.read_csv(cal_path, header=None)[0]).tolist()
    if len(actual_cal) != manifest["calendar"]["days"] or actual_cal != sorted(set(actual_cal)):
        raise ValueError("Qlib calendar missed exchange days")
    expected_lo, expected_hi = manifest["calendar"]["first"], manifest["calendar"]["last"]
    if [str(actual_cal[0].date()), str(actual_cal[-1].date())] != [expected_lo, expected_hi]:
        raise ValueError("Qlib calendar endpoints differ from exchange calendar")
    expected_cal = {pd.Timestamp(day) for day in manifest["calendar"]["dates"]}
    if set(actual_cal) != expected_cal:
        missing = sorted(expected_cal - set(actual_cal))
        extra = sorted(set(actual_cal) - expected_cal)
        raise ValueError(f"Exact calendar mismatch: missing={[str(x.date()) for x in missing[:3]]}, unexpected={[str(x.date()) for x in extra[:3]]}")

    def instrument_symbols(text_file: Path) -> set[str]:
        return {str(x.split("\t")[0]).upper() for x in text_file.read_text(encoding="utf-8").splitlines() if x.strip()}

    generated = {p.parent.name for p in (tmp / "features").glob("*/close.day.bin")}
    generated_upper = {name.upper() for name in generated}
    if generated_upper != set(manifest["universe"]):
        raise ValueError(f"Provider instruments differ: {generated}")
    if instrument_symbols(tmp / "instruments" / "all.txt") != generated_upper:
        raise ValueError("instruments/all.txt does not match features symbols")
    for p in (tmp / "features").iterdir():
        if p.is_dir() and p.name != p.name.lower():
            raise ValueError(f"Non-lowercase Qlib feature directory: {p.name}")
    for p in generated:
        vals = np.fromfile(tmp / "features" / p.lower() / "close.day.bin", dtype="<f4")
        if len(vals) < 2:
            raise ValueError(f"Malformed close.day.bin for {p}")
    # Atomic publication: tmp is fully validated before it can replace the old provider.
    backup = work / "provider_previous"
    replaced = work / "provider_replaced"
    if backup.exists():
        shutil.rmtree(backup)
    if replaced.exists():
        shutil.rmtree(replaced)
    if target.exists():
        shutil.copytree(target, backup)
        target.rename(replaced)
    tmp.rename(target)
    if (work / "provider_replaced").exists():
        shutil.rmtree(work / "provider_replaced")
    return {"output": str(target), "fields": fields.split(","), "universe": len(generated), "calendar_days": len(actual_cal), "cmd": cmd[1:], "log": str(work / "dump.log")}
