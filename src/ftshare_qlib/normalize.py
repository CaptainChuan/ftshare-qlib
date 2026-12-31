"""Canonical daily bars and explicit Qlib factor normalization.

Qlib expects $factor = adjusted_price / raw_price. FtShare adj_factor is a
*daily multiplicative* factor. We compose it into A_t and use a first-bar anchor.
Do not confuse A_t with the separate ex_adj_factor field returned by the API.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import RAW_FIELDS, SCHEMA_VERSION
from .client import TZ, date_of, day_str

PRICE = ("open", "high", "low", "close")


def normalize_symbol(symbol: str) -> str:
    text = symbol.upper().strip()
    aliases = {"XSHG": "SH", "XSHE": "SZ"}
    if "." in text:
        code, market = text.rsplit(".", 1)
        market = aliases.get(market, market)
    else:
        code, market = text[:6], text[6:].lstrip("_-")
    normalized = f"{market}{code}"
    if not re.fullmatch(r"(SH|SZ)\d{6}", normalized):
        raise ValueError(f"Unsupported stock symbol {symbol!r}; this adapter is for SH/SZ stocks only")
    return normalized


def factor_table(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        raise ValueError("No adjustment-factor records")
    f = pd.DataFrame(rows)
    f["date"] = pd.to_datetime(f["trade_date"].astype(str).str.replace("-", "").str[:8], format="%Y%m%d")
    if f["date"].duplicated().any():
        raise ValueError("Duplicate factor trade_date")
    if "adj_factor" not in f.columns:
        raise ValueError("adj_factor is absent; a silent default would erase corporate actions")
    f["daily_factor"] = pd.to_numeric(f["adj_factor"], errors="raise")
    if f["daily_factor"].isna().any() or (f["daily_factor"] <= 0).any() or not np.isfinite(f["daily_factor"]).all():
        raise ValueError("Invalid daily adjustment factor")
    return f.set_index("date").sort_index()


def calendar_table(payload: dict) -> list[pd.Timestamp]:
    response = payload.get("response", payload)
    data = response.get("data", [])
    if isinstance(data, dict):
        data = [data]
    dates = []
    for item in data:
        dates.extend(item.get("trade_dates") or [])
    if not dates:
        raise ValueError("No exchange trading dates returned")
    return sorted(pd.to_datetime(pd.Series([day_str(x) for x in dates], dtype=str), format="%Y%m%d").unique())


def load_symbol_batch(raw_dir: Path):
    for path in sorted(raw_dir.glob("day_batch_*.json")):
        wb = json.loads(path.read_text(encoding="utf-8"))
        if wb["request"]["args"].get("adjust_kind", "none") != "none":
            raise ValueError("Only unadjusted bars can be used as canonical raw input")
        for item in wb["response"]["data"]:
            if isinstance(item, dict) and isinstance(item.get("items"), list):
                symbol = item.get("symbol") or item.get("trade_code")
                for bar in item["items"]:
                    yield {**bar, "symbol": symbol, "trade_code": bar.get("trade_code", symbol)}
            else:
                symbol = item.get("symbol") or item.get("trade_code")
                yield {**item, "trade_code": item.get("trade_code", symbol)}


def raw_record(raw_dir: Path, kind: str, tool: str | None = None, required_args: dict | None = None) -> dict:
    """Load the one cache whose full request identity matches, supporting hash-suffixed names."""
    required_args = required_args or {}
    found = []
    for file in sorted(raw_dir.glob(kind + "*.json")):
        wrapper = json.loads(file.read_text(encoding="utf-8"))
        request = wrapper.get("request", {})
        if file.name == kind + ".json":
            # A normalised, explicitly named fixture/legacy raw snapshot is acceptable.
            found_request_ok = tool is None or request.get("tool", tool) == tool
            if found_request_ok and all(request.get("args", {}).get(key, required_args[key]) == value for key, value in required_args.items()):
                found.append(wrapper)
                continue
        if request.get("kind") != kind:
            continue
        if tool is not None and request.get("tool") != tool:
            continue
        if any(request.get("args", {}).get(key) != value for key, value in required_args.items()):
            continue
        found.append(wrapper)
    if len(found) != 1:
        raise ValueError(f"Expected exactly one exact-request cache for {kind}, found {len(found)}")
    return found[0]


def nested_records(response: dict) -> list[dict]:
    data = response["data"] if "data" in response else response
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if "records" in data:
            return data["records"]
        if "items" in data:
            return data["items"]
        return [data]
    raise ValueError("Unexpected response data shape")


def normalize_bars(rows: list[dict], factors: pd.DataFrame, calendar: list[pd.Timestamp], start: str, end: str,
                   allow_missing_calendar_rows: bool = False, adjustment_mode: str = "daily_factors",
                   forward_rows: list[dict] | None = None) -> tuple[pd.DataFrame, dict]:
    """Normalize one stock; invalid values fail instead of silently converting to zero."""
    if not rows:
        raise ValueError("No daily bars for stock")
    df = pd.DataFrame(rows)
    if "symbol" not in df or "trade_code" not in df:
        raise ValueError("Stock identity must appear in both symbol and trade_code")
    codes = {normalize_symbol(s) for s in df["symbol"].tolist()} | {normalize_symbol(s) for s in df["trade_code"].tolist()}
    if len(codes) != 1:
        raise ValueError(f"Mixed symbols in one stock batch: {sorted(codes)}")
    df["symbol"] = next(iter(codes))
    if "ts_millis" not in df:
        raise ValueError("Daily bar needs a source ts_millis timestamp")
    df["source_ts_ms"] = pd.to_numeric(df["ts_millis"], errors="raise").astype("int64")
    df["date"] = df["source_ts_ms"].map(lambda x: pd.Timestamp(date_of(int(x))))
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].copy()
    if df.empty:
        raise ValueError("No bars remain in requested window")
    if df["date"].duplicated().any():
        raise ValueError("Duplicate trading dates for the same stock")
    absent_dates = sorted(set(df["date"]) - set(calendar))
    if absent_dates:
        raise ValueError(f"Source bars on non-exchange days: {absent_dates[:3]}")
    required_days = {day for day in calendar if df["date"].min() <= day <= df["date"].max()}
    missing_days = sorted(required_days - set(df["date"]))
    if missing_days and not allow_missing_calendar_rows:
        raise ValueError(f"Missing source bars on {len(missing_days)} exchange/trading days (first: {missing_days[0].date()}). Cannot infer suspension from absent rows; explicitly audit them before setting allow_missing_calendar_rows=True")
    df = df.sort_values("date").reset_index(drop=True)
    for field in PRICE:
        if field not in df:
            raise ValueError(f"Missing daily price field {field}")
        df["raw_" + field] = pd.to_numeric(df[field], errors="raise")
        if not np.isfinite(df["raw_" + field]).all():
            raise ValueError(f"Non-finite OHLC price in {field}")
        if (df["raw_" + field] <= 0).any():
            raise ValueError(f"OHLC must be positive; zero is not a legal price to reclassify as suspension ({field})")
    if "volume" not in df or "turnover" not in df:
        raise ValueError("Both volume(shares) and turnover(yuan) are required")
    df["raw_volume"] = pd.to_numeric(df["volume"], errors="raise")
    df["turnover"] = pd.to_numeric(df["turnover"], errors="raise")
    df["volume"] = df["raw_volume"]
    df["money"] = df["turnover"]

    date_set = set(df["date"])
    missing_factor_days = sorted(date_set - set(factors.index))
    if missing_factor_days:
        raise ValueError(f"Missing factor records for {len(missing_factor_days)} trading days (first: {missing_factor_days[0].date()})")
    # A_t is composed only from DAILY factors, never from a future snapshot's
    # ex_adj_factor value. This also makes the adjustment choice testable.
    # Compose over the whole cached factor frame before cutting the bar window.
    composed = factors["daily_factor"].cumprod()
    df["A_t"] = composed.reindex(df["date"]).to_numpy()
    if df["A_t"].isna().any():
        raise ValueError("Adjustment composition left an unsupported date")

    valid = (df["raw_volume"] > 0)
    for field in RAW_FIELDS:
        valid &= np.isfinite(df[field]) & (df[field] > 0)
    first_valid = int(valid.idxmax()) if valid.any() else -1
    if first_valid < 0:
        raise ValueError("No valid traded bar for this symbol")
    p0 = float(df.loc[first_valid, "raw_close"])
    a0 = float(df.loc[first_valid, "A_t"])
    if not np.isfinite(p0) or p0 <= 0 or not np.isfinite(a0) or a0 <= 0:
        raise ValueError("Invalid first-bar factor anchor")
    anchor = a0 * p0
    if adjustment_mode == "forward_snapshot":
        if forward_rows is None:
            raise ValueError("forward_snapshot requires real FtShare forward bars for every symbol and date")
        fq = pd.DataFrame(forward_rows).copy()
        fq["date"] = pd.to_numeric(fq["ts_millis"], errors="raise").astype("int64").map(lambda x: pd.Timestamp(date_of(int(x))))
        if fq["date"].duplicated().any():
            raise ValueError("Duplicate forward dates for symbol")
        fq = fq.set_index("date").sort_index()
        if not set(df["date"]).issubset(set(fq.index)):
            raise ValueError("Not every raw bar has a verified adjusted-price observation")
        f0 = float(fq.iloc[0]["close"])
        if f0 <= 0:
            raise ValueError("Invalid forward normalization anchor")
        for field in PRICE:
            fq_field = pd.to_numeric(fq.loc[df["date"], field], errors="raise")
            if not np.isfinite(fq_field).all() or (fq_field <= 0).any():
                raise ValueError("Invalid forward prices in the same source window")
        # Factor is still adjusted/raw by construction, using only directly
        # observed same-source open/high/low/close fields. No ex_adj_factor assumption.
        df["factor"] = pd.to_numeric(fq.loc[df["date"], "close"], errors="raise").to_numpy() / f0 / df["raw_close"].to_numpy()
    elif adjustment_mode == "daily_factors":
        df["factor"] = df["A_t"] / anchor
    else:
        raise ValueError(f"Unknown adjustment_mode: {adjustment_mode}")
    nonpositive = ~valid
    df.loc[nonpositive, ["A_t", "factor"]] = np.nan

    for field in PRICE:
        df[field] = df["raw_" + field] * df["factor"]
    df["volume"] = df["raw_volume"] / df["factor"]
    df["money"] = df["turnover"]  # actual traded yuan; NOT money/volume_vwap
    df["vwap"] = (df["turnover"] / df["raw_volume"]) * df["factor"]

    if (df.loc[valid, "raw_high"] < df.loc[valid, "raw_low"]).any():
        raise ValueError("Source high < low")
    pmax = df.loc[valid, ["raw_open", "raw_close", "raw_high", "raw_low"]].max(axis=1)
    pmin = df.loc[valid, ["raw_open", "raw_close", "raw_high", "raw_low"]].min(axis=1)
    if ((df.loc[valid, "raw_high"] + 1e-9 < pmax) | (df.loc[valid, "raw_low"] - 1e-9 > pmin)).any():
        raise ValueError("Source OHLC outside high/low")
    df["change"] = df["raw_close"].pct_change(fill_method=None)
    for field in ("factor", "vwap", "money", "volume", "change"):
        df.loc[nonpositive, field] = np.nan
    for field in ("open", "high", "low", "close"):
        df.loc[nonpositive, field] = np.nan

    report = {
        "symbol": str(df["symbol"].iloc[0]),
        "bars": int(df.shape[0]),
        "valid_bars": int(valid.sum()),
        "first_trade_date": str(df["date"].min().date()),
        "last_trade_date": str(df["date"].max().date()),
        "first_raw_close": p0,
        "factor_definition": ("forward close / first forward close / raw close; Qlib price = raw * factor" if adjustment_mode == "forward_snapshot" else "A_t = cumprod(FtShare.adj_factor normalized to 1 at first requested bar); factor = A_t / (A_first * raw_close_first)"),
        "raw_price_check": "close / factor = raw_close",
        "volume_unit": "source shares; Qlib volume = source shares / factor",
        "money_unit": "source traded yuan (unadjusted)",
        "suspended_or_zero_volume_bars": int((~valid).sum()),
        "ex_adj_factor_used": False,
        "adjustment_mode": adjustment_mode,
        "forward_samples_cover_all_raw_bars": adjustment_mode != "forward_snapshot" or len(forward_rows or []) == len(df),
        "time_zone": "Asia/Shanghai",
        "source_files": sorted({str(x.get("trade_code", "")) for x in rows if "trade_code" in x}),
    }
    return df, report


def stage_all(raw_dir: Path, universe: list[str], start: str, end: str) -> tuple[dict[str, pd.DataFrame], list[dict], list[pd.Timestamp], dict]:
    calendar_path = raw_dir / "calendar.json"
    if calendar_path.exists():
        wrapper = json.loads(calendar_path.read_text(encoding="utf-8"))
    else:
        wrapper = raw_record(raw_dir, "calendar", "ft_v1_time_trading_calendar")
    calendar = calendar_table(wrapper)
    grouped: dict[str, list[dict]] = {s: [] for s in universe}
    for bar in load_symbol_batch(raw_dir):
        symbol = normalize_symbol(str(bar.get("symbol") or bar.get("trade_code")))
        if "trade_code" not in bar:
            bar["trade_code"] = bar["symbol"]
        if symbol in grouped:
            grouped[symbol].append(bar)
    seen = [s for s, bars in grouped.items() if bars]
    if sorted(seen) != sorted(universe):
        raise ValueError(f"Universe mismatch: only {len(seen)}/{len(universe)} stocks returned")
    tables, reports = {}, []
    forward_rows = []
    for symbol in universe:
        wrapper = raw_record(raw_dir, "factor_" + symbol, "ft_v1_stock_adjust_factor", {"symbol": f"{symbol[2:]}.{symbol[:2]}"})
        factors = factor_table(nested_records(wrapper["response"]))
        tbl, rep = normalize_bars(grouped[symbol], factors, calendar, start, end)
        tables[symbol] = tbl
        reports.append(rep)
    reconcile = reconcile_forward(raw_dir, tables)
    return tables, reports, calendar, reconcile


def reconcile_forward(raw_dir: Path, tables: dict[str, pd.DataFrame]) -> dict:
    """Optional independent FTShare forward-price oracle, never a substitute for raw data."""
    checks = []
    for path in sorted(raw_dir.glob("forward_batch_*.json")):
        pack = json.loads(path.read_text(encoding="utf-8"))
        for group in pack["response"]["data"]:
            symbol = normalize_symbol(group["symbol"])
            tb = tables[symbol].set_index("date")
            oracle_first = float(group["items"][0]["close"])
            if oracle_first <= 0:
                raise ValueError("Invalid first forward price for normalization")
            for row in group["items"]:
                day = pd.Timestamp(date_of(row["ts_millis"]))
                # Qlib normalizes its first adjusted close to 1. Compare the
                # oracle on the same normalized basis, not absolute yuan levels.
                price = float(row["close"]) / oracle_first
                expected = float(tb.loc[day, "close"])
                if price > 0:
                    checks.append({"symbol": symbol, "date": str(day.date()), "ftshare_forward": price, "computed": expected, "relative_error": abs(expected / price - 1)})
    if checks:
        maximum = max(x["relative_error"] for x in checks)
        return {"compared_bars": len(checks), "max_relative_error": maximum, "tolerance": 0.000051, "pass": maximum <= 0.000051, "samples": checks[:5]}
    return {"compared_bars": 0, "status": "not_requested"}
