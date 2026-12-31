"""Real ETF daily price bands, explicit cache loading, and coverage gates."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from .etf_pipeline import _symbol as canonical_etf_symbol
from ..client import FtShareClient, _etf_symbol, _rows_and_page, _safe_code, _validate_etf_response, day_str
from ..io import atomic_json, sha256
from ..normalize import raw_record


def execution_limit_args(symbol: str, start: str, end: str) -> dict[str, Any]:
    return {"symbol": _etf_symbol(symbol), "instrument_type": "etf", "start_date": int(day_str(start)), "end_date": int(day_str(end)), "page_size": 500}


def _read_cache(client: FtShareClient, kind: str, args: dict[str, Any], raw_dir: Path) -> tuple[dict[str, Any], Path]:
    path = client._cache_path(kind, "ft_v1_stk_limit", args, True)
    if not path.is_file():
        raise ValueError(f"No validated {kind} cache; run etf --fetch before offline discrete replay")
    evidence = raw_record(raw_dir, kind, "ft_v1_stk_limit", args)
    # raw_record returns the complete request/response wrapper. Keeping both
    # pieces avoids accidentally treating the outer wrapper as raw API data.
    return {"request": evidence["request"], "response": evidence["response"]}, path


def load_execution_limits(
    symbols: list[str],
    start: str,
    end: str,
    raw_dir: Path,
    *,
    required_days: list[pd.Timestamp] | None = None,
    allow_network: bool = False,
    refresh: bool = False,
    endpoint: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return actual bands indexed only by observed instrument/day combinations.

    An explicit --fetch is required to initialize a missing cache. Offline mode
    reads already validated matching cache only and never calls the SDK.
    """
    start, end = day_str(start), day_str(end)
    if start > end:
        raise ValueError("Limit-price history start must not follow its end")
    symbols = [_etf_symbol(symbol) for symbol in symbols]
    qlib_symbols = [canonical_etf_symbol(symbol) for symbol in symbols]
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("Need a nonempty, unique ETF universe for price bands")
    expected_days = {pd.Timestamp(day).normalize() for day in (required_days or [])}
    client_kwargs = {"timeout": 45}
    if endpoint is not None:
        client_kwargs["endpoint"] = endpoint
    client = FtShareClient(raw_dir, **client_kwargs)
    records: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for symbol in symbols:
        kind = f"execution_limit_{_safe_code(symbol)}"
        args = execution_limit_args(symbol, start, end)
        if allow_network:
            wrapper = client.fetch(kind, "ft_v1_stk_limit", args, all_pages=True, refresh=refresh)
            path = client._cache_path(kind, "ft_v1_stk_limit", args, True)
            if not path.is_file():
                raise ValueError("No immutable file identity exists for the limit-history response")
        else:
            wrapper, path = _read_cache(client, kind, args, raw_dir)
        response = wrapper["response"]
        _validate_etf_response("ft_v1_stk_limit", args, response)
        rows, _ = _rows_and_page(response)
        if rows is None:
            raise ValueError(f"Unexpected limit-history response for {symbol}")
        seen_dates = set()
        for row in rows:
            actual_symbol = _etf_symbol(row.get("symbol", symbol))
            if actual_symbol != symbol:
                raise ValueError(f"Band response contains a different symbol: {actual_symbol}")
            if "instrument_type" in row and str(row["instrument_type"]).lower() != "etf":
                raise ValueError("A stock/cb band cannot substitute for an ETF band")
            text = str(row.get("trade_date", ""))
            day = pd.to_datetime(text, format="%Y%m%d" if text.isdigit() and len(text) == 8 else None, errors="raise")
            if day in seen_dates:
                raise ValueError(f"Duplicate real band at {symbol}/{day.date()}")
            seen_dates.add(day)
            if not (pd.Timestamp(start) <= day <= pd.Timestamp(end)):
                raise ValueError("Band observations fall outside the requested window")
            protected: dict[str, Any] = {"instrument": canonical_etf_symbol(symbol), "datetime": day}
            # Only the real numeric source fields are accepted. Null remains null.
            for field in ("pre_close", "up_limit", "down_limit"):
                protected[field] = row.get(field)
            records.append(protected)
        if expected_days and seen_dates != expected_days:
            raise ValueError(f"Incomplete actual price-band calendar for {symbol}: expected {len(expected_days)}, observed {len(seen_dates)}")
        retrieved_at = wrapper.get("request", {}).get("fetched_at")
        if not isinstance(retrieved_at, str) or not retrieved_at:
            raise ValueError(f"Missing actual cache retrieval timestamp for {symbol}")
        # This filename/hash identifies the raw response wrapper, not an API key.
        sources.append({"symbol": symbol, "qlib_symbol": canonical_etf_symbol(symbol), "kind": kind, "args": args, "rows": len(rows), "cache_file": path.name, "raw_wrapper_sha256": sha256(path), "retrieved_at": retrieved_at, "source_as_of_not_announcement_time": retrieved_at})
    if not records:
        raise ValueError("No real price-band observations were loaded")
    frame = pd.DataFrame.from_records(records).set_index(["instrument", "datetime"]).sort_index()
    if frame.index.has_duplicates:
        raise ValueError("Combined price bands contain duplicate instrument/day keys")
    if set(frame.index.get_level_values("instrument").unique()) != set(qlib_symbols):
        raise ValueError("Price-band instruments do not cover the requested ETF universe")
    for column in ("pre_close", "up_limit", "down_limit"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    report = {
        "status": "pass", "source_tool": "ft_v1_stk_limit", "instrument_type": "etf",
        "index_symbol_convention": "Qlib uppercase exchange-prefix symbols; raw API fields/cache identities preserved in sources",
        "rows": len(frame), "symbols": len(symbols), "start": start, "end": end,
        "calendar_coverage_checked": bool(expected_days), "expected_day_count": len(expected_days),
        "frame_sha256": hashlib.sha256(frame.to_csv(date_format="%Y-%m-%d").encode("utf-8")).hexdigest(),
        "sources": sources, "cache_only_when_not_explicitly_fetched": not allow_network,
        "raw_null_policy": "Keep source nulls; never infer a percentage or a prior band",
        "no_order_or_live_execution": True, "not_a_guaranteed_fill": True,
    }
    atomic_json(raw_dir / "execution_limits_summary.json", report)
    return frame, report
