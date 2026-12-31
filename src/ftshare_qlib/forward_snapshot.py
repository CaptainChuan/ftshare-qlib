"""Strict FTShare raw+forward snapshot conversion to canonical Qlib staging.

This mode deliberately does not assume the returned daily factors are the
implementation behind the provider's forward-adjusted series. It derives the
Qlib restoration factor from observed raw and adjusted fields only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import FEATURE_FIELDS, RAW_FIELDS, SCHEMA_VERSION
from .io import atomic_json, sha256
from .normalize import calendar_table, date_of, factor_table, load_symbol_batch, nested_records, normalize_bars, normalize_symbol, raw_record
from .pipeline import canonical_columns, create_duckdb, parquet_write


def stage_forward_snapshot(raw_dir: Path, staging: Path, universe: list[str], start: str, end: str) -> dict:
    cal_payload = raw_record(raw_dir, "calendar", "ft_v1_time_trading_calendar")
    calendar = calendar_table(cal_payload)
    grouped: dict[str, list[dict]] = {s: [] for s in universe}
    for row in load_symbol_batch(raw_dir):
        symbol = normalize_symbol(row["symbol"])
        if symbol in grouped:
            row["trade_code"] = row.get("trade_code", row["symbol"])
            grouped[symbol].append(row)
    if any(set(dates) != set(universe) for dates in [grouped]):
        raise ValueError("The raw batch does not exactly cover the configured universe")

    forwards = {}
    for path in sorted(raw_dir.glob("forward_batch_*.json")):
        wrapper = json.loads(path.read_text(encoding="utf-8"))
        args = wrapper["request"]["args"]
        if args.get("adjust_kind") != "forward" or {normalize_symbol(symbol) for symbol in args.get("symbols", [])} != set(universe):
            continue
        for group in wrapper["response"]["data"]:
            forwards[normalize_symbol(group["symbol"])] = group.get("items", [])
    if set(forwards) != set(universe):
        raise ValueError("Forward and raw batches do not cover exactly the same stocks")

    tables = {}
    for symbol in universe:
        wrapper = raw_record(raw_dir, "factor_" + symbol, "ft_v1_stock_adjust_factor", {"symbol": symbol[2:] + "." + symbol[:2]})
        factors = factor_table(nested_records(wrapper["response"]))
        tables[symbol], _ = normalize_bars(grouped[symbol], factors, calendar, start, end,
                                            adjustment_mode="forward_snapshot", forward_rows=forwards[symbol])

    staging = staging.resolve()
    staging.mkdir(parents=True, exist_ok=True)
    allowed = {symbol.lower() + ".parquet" for symbol in universe}
    for path in staging.iterdir():
        if path.is_file() and path.suffix == ".parquet" and path.name not in allowed:
            raise ValueError("Unexpected stale parquet would contaminate the provider: " + path.name)
    fields = canonical_columns()
    files, symbol_reports = [], []
    for symbol, frame in tables.items():
        path = staging / (symbol.lower() + ".parquet")
        parquet_write(frame[fields], path)
        hashes = None
        files.append({"symbol": symbol, "file": path.name, "rows": len(frame), "sha256": sha256(path)})
        symbol_reports.append({"symbol": symbol, "rows": len(frame),
                           "start": str(frame["date"].min().date()),
                           "end": str(frame["date"].max().date()),
                           "adjustment_mode": "forward_snapshot"})
    report = {
        "schema_version": SCHEMA_VERSION,
        "universe": list(universe),
        "universe_kind": "explicit_static_demo_not_PIT_index",
        "adjustment_mode": "forward_snapshot",
        "adjustment_source": "raw none + forward adjusted observations of same instrument/date",
        "factor_definition": "(observed forward close / first observed forward close) / observed raw close",
        "calendar": {"days": len(calendar), "first": str(calendar[0].date()),
                     "last": str(calendar[-1].date()), "dates": [str(x.date()) for x in calendar],
                     "source": "ft_v1_time_trading_calendar"},
        "files": files,
        "symbols": symbol_reports,
        "raw_sources": [str(p.name) for p in sorted(raw_dir.glob("*.json"))],
        "validation": {
            "raw_price_identity": "For every valid raw field: Qlib price / Qlib factor = original raw price",
            "volume_unit": "raw shares / Qlib factor",
            "money_unit": "unadjusted traded yuan",
            "vwap_unit": "(raw traded yuan / raw shares) * Qlib factor",
            "change_unit": "raw close / previous raw close - 1",
            "no_history_lookahead": "Both price series are extracted for the identical explicit as-of window",
            "daily_ex_factor_used_as_qfactor": False,
            "handwritten_daily_factor_construct_used": False,
        },
        "warnings": ["A full rebuilt snapshot is required when raw or adjusted data is revised.", "Static demo universe is not a proof of point-in-time index membership."],
    }
    atomic_json(staging / "manifest.json", report)
    create_duckdb(staging, tables, calendar, universe)
    return report
