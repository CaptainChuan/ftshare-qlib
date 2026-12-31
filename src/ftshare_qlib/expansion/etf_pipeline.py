"""Strict, offline ETF cache-to-Qlib conversion.

Only raw FTShare wrappers (``request``/``response``) are consumed.  In
particular, Qlib's restoration factor is calculated from paired raw and
forward *price observations*.  ETF NAV/share adjustment factors, and legacy
ex-adjustment factors, are diagnostic inputs, never Qlib factors.

This module deliberately does not import ``client.py`` or any network code.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import RESEARCH_SCHEMA_VERSION
from .. import FEATURE_FIELDS, RAW_FIELDS
from ..io import atomic_json, sha256


CN_TZ = dt.timezone(dt.timedelta(hours=8), name="Asia/Shanghai")
UTC = dt.timezone.utc
PRICES = ("open", "high", "low", "close")
QLIB_COLUMNS = ["symbol", "date", *FEATURE_FIELDS, *RAW_FIELDS,
                "raw_volume", "turnover", "source_ts_ms"]
MINUTE_COLUMNS = ["symbol", "date", "datetime", "ts_millis", "source_open_ts_ms",
                  "open", "high", "low", "close", "volume", "turnover", "interval",
                  "source_file"]
NAV_COLUMNS = ["instrument", "trade_code"]
SHARE_COLUMNS = ["instrument", "etf_code", "trade_code", "fund_share",
                 "statistics_period", "trade_date"]


def _day(value: Any) -> pd.Timestamp:
    """Parse an explicit YYYYMMDD/ISO date; never infer a time of day."""
    text = str(value).strip().replace("-", "").replace("/", "")
    if not re.match(r"^\d{8}", text):
        raise ValueError(f"Expected YYYYMMDD or ISO date, got {value!r}")
    return pd.Timestamp(dt.datetime.strptime(text[:8], "%Y%m%d"))


def _day_text(value: Any) -> str:
    return _day(value).strftime("%Y%m%d")


def _ms(day: Any, *, end: bool = False) -> int:
    stamp = dt.datetime.strptime(_day_text(day), "%Y%m%d").replace(tzinfo=CN_TZ)
    result = int(stamp.timestamp() * 1000)
    return result + 86_399_999 if end else result


def _from_ms(value: Any) -> pd.Timestamp:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Unix millisecond timestamp: {value!r}") from exc
    return pd.Timestamp(dt.datetime.fromtimestamp(number / 1000, CN_TZ))


def _symbol(value: Any, *, allow_of: bool = False) -> str:
    """Return an unambiguous entity id; an OF fund is not assigned an exchange."""
    text = str(value).strip().upper()
    match = re.fullmatch(r"(?:(SH|SZ|XSHG|XSHE|OF))?([._-]?)(\d{6})(?:\.(SH|SZ|XSHG|XSHE|OF))?",
                         text)
    if not match:
        raise ValueError(f"Unsupported ETF security identifier: {value!r}")
    prefix, _, code, suffix = match.groups()
    markets = [x for x in (prefix, suffix) if x]
    if len(set(markets)) > 1:
        # SH510300.SZ is evidently inconsistent; common suffix aliases are
        # safely equivalent, but cannot silently become a different exchange.
        normalized = {"XSHG": "SH", "XSHE": "SZ"}
        if len({normalized.get(x, x) for x in markets}) != 1:
            raise ValueError(f"Mixed exchange identifiers: {value!r}")
    market = markets[-1] if markets else None
    if market is None or market == "OF":
        if allow_of and (market == "OF" or text.isdigit()):
            return f"OF{code}"
        raise ValueError(f"ETF exchange is required: {value!r}")
    return ("SH" if market == "XSHG" else "SZ" if market == "XSHE" else market) + code


def _numeric(frame: pd.DataFrame | pd.Series, field: str, *, where: str) -> pd.Series:
    if isinstance(frame, pd.Series):
        source = frame
    elif field in frame:
        source = frame[field]
    else:
        raise ValueError(f"Missing {field} in {where}")
    try:
        result = pd.to_numeric(source, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {field} in {where}") from exc
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite {field} in {where}")
    return result


def _positive_prices(frame: pd.DataFrame, *, where: str) -> None:
    for field in PRICES:
        values = _numeric(frame, field, where=where)
        if (values <= 0).any():
            raise ValueError(f"Non-positive {field} in {where}")
    if (frame["high"].astype(float) < frame["low"].astype(float)).any():
        raise ValueError(f"Source high < low in {where}")
    high = frame["high"].astype(float) + 1e-10
    low = frame["low"].astype(float) - 1e-10
    for field in ("open", "close"):
        values = frame[field].astype(float)
        if (values > high).any() or (values < low).any():
            raise ValueError(f"{field} is outside source high/low in {where}")


def _read_wrapper(path: Path) -> dict[str, Any]:
    try:
        wrapper = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable raw cache {path.name}: {type(exc).__name__}") from exc
    if not isinstance(wrapper, dict) or not isinstance(wrapper.get("response"), dict):
        raise ValueError(f"Raw cache must contain request/response: {path.name}")
    if not isinstance(wrapper.get("request"), dict):
        raise ValueError(f"Raw cache lacks request provenance: {path.name}")
    response = wrapper["response"]
    code = response.get("code")
    if code is not None and str(code) not in {"0", "200"}:
        raise ValueError(f"Unsuccessful FTShare response in {path.name}: code={code}")
    if "data" not in response or response["data"] is None:
        raise ValueError(f"Absent FTShare data in {path.name}")
    _check_pagination(response, path)
    return wrapper


def _check_pagination(response: dict[str, Any], path: Path) -> None:
    data = response.get("data")
    metadata = response.get("metadata")
    pagination = metadata.get("pagination", {}) if isinstance(metadata, dict) else {}
    has_more = pagination.get("has_more") is True
    truncated = metadata.get("truncated") is True if isinstance(metadata, dict) else False
    if has_more or truncated:
        raise ValueError(f"Truncated/unmerged paginated response: {path.name}")
    if isinstance(data, dict):
        pages, page = data.get("pages"), data.get("page", data.get("pageNum", 1))
        if pages is not None and int(pages) > int(page or 1):
            raise ValueError(f"Unmerged pages in raw response: {path.name}")


def _rows(response: dict[str, Any], *, name: str) -> list[dict[str, Any]]:
    data = response["data"]
    if isinstance(data, list):
        result = data
    elif isinstance(data, dict):
        if isinstance(data.get("records"), list):
            result = data["records"]
        elif isinstance(data.get("items"), list):
            result = data["items"]
        elif any(field in data for field in ("trade_dates", "trading_dates", "dates")):
            result = [data]
        elif "trade_code" in data or "symbol" in data or "etf_code" in data:
            result = [data]
        else:
            raise ValueError(f"Unsupported record-list shape for {name}")
    else:
        raise ValueError(f"Unexpected data shape for {name}")
    if not all(isinstance(item, dict) for item in result):
        raise ValueError(f"Non-object row in {name}")
    return result


def _groups(response: dict[str, Any], *, name: str) -> list[tuple[str, list[dict[str, Any]]]]:
    data = response["data"]
    if isinstance(data, dict) and isinstance(data.get("items"), list) and "symbol" not in data:
        data = data["items"]
    if not isinstance(data, list):
        raise ValueError(f"Grouped {name} response must have a data list")
    answer = []
    for group in data:
        if not isinstance(group, dict) or not group.get("symbol") or not isinstance(group.get("items"), list):
            raise ValueError(f"Each {name} group must contain symbol/items")
        if group.get("total") is not None and int(group["total"]) != len(group["items"]):
            raise ValueError(f"Group total differs from items for {name}")
        if not all(isinstance(item, dict) for item in group["items"]):
            raise ValueError(f"Non-object bar in {name}")
        answer.append((_symbol(group["symbol"]), group["items"]))
    return answer


def _kind(request: dict[str, Any], path: Path) -> str:
    # Request identity is authoritative; filenames are human hints, not joins.
    kind = request.get("kind")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"Missing request.kind in raw cache {path.name}")
    return kind


def _request_symbols(args: dict[str, Any], *, where: str) -> set[str]:
    symbols = args.get("symbols")
    if not isinstance(symbols, list) or not symbols or len(symbols) > 20:
        raise ValueError(f"{where} request must contain 1..20 symbols")
    result = [_symbol(value) for value in symbols]
    if len(result) != len(set(result)):
        raise ValueError(f"Duplicate requested symbol in {where}")
    return set(result)


def _window(args: dict[str, Any], start: str, end: str, *, where: str) -> tuple[int, int]:
    since, until = args.get("since_ts_millis"), args.get("until_ts_millis")
    if since is None or until is None:
        raise ValueError(f"Missing source timestamps in {where}")
    since, until = int(since), int(until)
    if since > until or _from_ms(since).date() != _day(start).date() or _from_ms(until).date() != _day(end).date():
        raise ValueError(f"Cache and requested time window differ in {where}")
    return since, until


def _source_entry(path: Path, wrapper: dict[str, Any]) -> dict[str, Any]:
    request = wrapper["request"]
    return {"file": path.name, "sha256": sha256(path), "kind": request.get("kind"),
            "tool": request.get("tool"), "args": request.get("args"),
            "fetched_at": request.get("fetched_at"), "source": request.get("source")}


def _daily_batches(raw_dir: Path, start: str, end: str) -> tuple[dict[str, list[dict]], dict[str, list[dict]], list[dict]]:
    series: dict[str, list[tuple[Path, dict[str, Any], set[str], int, int]]] = {"none": [], "forward": []}
    sources = []
    for path in sorted(raw_dir.glob("etf_*batch*.json")):
        wrapper = _read_wrapper(path)
        path_name = path.name
        request = wrapper["request"]
        kind = _kind(request, path)
        mode = "none" if kind.startswith("etf_day_batch_") else "forward" if kind.startswith("etf_forward_batch_") else None
        if mode is None or request.get("tool") != "ft_v2_etf_candlesticks_batch":
            continue
        args = request.get("args")
        if not isinstance(args, dict) or args.get("adjust_kind") != mode or str(args.get("interval_unit", "")).lower() != "day":
            raise ValueError(f"ETF daily batch needs explicit adjust_kind={mode}/day: {path_name}")
        symbols = _request_symbols(args, where=path_name)
        since, until = _window(args, start, end, where=path_name)
        actual = _groups(wrapper["response"], name=path_name)
        if {symbol for symbol, _ in actual} != symbols or len(actual) != len(symbols):
            raise ValueError(f"Returned symbols differ from request in {path_name}")
        series[mode].append((path, wrapper, symbols, since, until))
        sources.append(_source_entry(path, wrapper))
    if not series["none"] or not series["forward"]:
        raise ValueError("ETF raw none and forward batches are both required in full")
    if len(series["none"]) != len(series["forward"]):
        raise ValueError("Raw and forward batch counts differ")
    batches = {mode: {(frozenset(symbols), since, until): (path, wrapper)
                      for path, wrapper, symbols, since, until in entries}
               for mode, entries in series.items()}
    for mode in series:
        if len(batches[mode]) != len(series[mode]):
            raise ValueError(f"Duplicate/ambiguous {mode} batch identity")
    if set(batches["none"]) != set(batches["forward"]):
        raise ValueError("Raw and forward batch request identities do not pair exactly")
    raw_by_symbol: dict[str, list[dict[str, Any]]] = {}
    forward_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for key in sorted(batches["none"], key=lambda x: (x[1], sorted(x[0]))):
        outputs = []
        for mode, destination in (("none", raw_by_symbol), ("forward", forward_by_symbol)):
            _, wrapper = batches[mode][key]
            grouped = dict(_groups(wrapper["response"], name=f"{mode}_batch"))
            if any(symbol in destination for symbol in grouped):
                raise ValueError(f"Duplicate {mode} group across batches")
            outputs.append(grouped)
        raw_groups, forward_groups = outputs
        for symbol in sorted(key[0]):
            raw_by_symbol[symbol] = raw_groups[symbol]
            forward_by_symbol[symbol] = forward_groups[symbol]
    return raw_by_symbol, forward_by_symbol, sources


def _calendar(raw_dir: Path, start: str, end: str) -> tuple[list[pd.Timestamp], dict[str, Any]]:
    files = _calendar_paths(raw_dir)
    if len(files) != 1:
        raise ValueError(f"Expected exactly one ETF CN trading calendar, found {len(files)}")
    wrapper = _read_wrapper(files[0])
    request = wrapper["request"]
    if request.get("tool", "ft_v1_time_trading_calendar") != "ft_v1_time_trading_calendar":
        raise ValueError("ETF calendar must come from ft_v1_time_trading_calendar")
    args = request.get("args", {})
    if "market" in args and args["market"] != "cn":
        raise ValueError("Non-CN calendar cannot validate an ETF")
    if args.get("start_date") is not None and _day_text(args["start_date"]) != _day_text(start):
        raise ValueError("Calendar start differs from requested start")
    if args.get("end_date") is not None and _day_text(args["end_date"]) != _day_text(end):
        raise ValueError("Calendar end differs from requested end")
    rows = _rows(wrapper["response"], name="calendar")
    dates = []
    for row in rows:
        values = row.get("trade_dates", row.get("trading_dates", row.get("dates")))
        if values is not None:
            if not isinstance(values, list):
                raise ValueError("trade_dates must be a list")
            dates.extend(_day(value) for value in values)
            continue
        value = next((row[key] for key in ("cal_date", "trade_date", "date") if row.get(key) is not None), None)
        if value is None:
            raise ValueError("Unknown CN calendar row shape")
        if row.get("is_open") is not None and str(row["is_open"]).lower() not in {"1", "true"}:
            continue
        dates.append(_day(value))
    calendar = sorted({value for value in dates if _day(start) <= value <= _day(end)})
    if not calendar:
        raise ValueError("No exchange trading dates in requested ETF window")
    payload = {"days": len(calendar), "first": calendar[0].strftime("%Y-%m-%d"),
               "last": calendar[-1].strftime("%Y-%m-%d"),
               "requested_start": _day_text(start), "requested_end": _day_text(end),
               "time_zone": "Asia/Shanghai", "source": "ft_v1_time_trading_calendar"}
    return calendar, payload


def _calendar_paths(raw_dir: Path) -> list[Path]:
    """The transport stores calendar beside etf_raw, not inside it."""
    local = sorted(raw_dir.glob("calendar*.json"))
    if local:
        return local
    if raw_dir.name.lower() == "etf_raw":
        return sorted(raw_dir.parent.glob("calendar*.json"))
    return []


def _bar_frame(items: list[dict[str, Any]], symbol: str, calendar_set: set[pd.Timestamp], *, forward: bool) -> pd.DataFrame:
    frame = pd.DataFrame(items)
    if frame.empty or "ts_millis" not in frame:
        raise ValueError(f"Missing daily bars/ts_millis for {symbol}")
    for key in ("symbol", "trade_code", "ts_code"):
        if key in frame and any(_symbol(value) != symbol for value in frame[key].dropna()):
            raise ValueError(f"Daily row identity differs from its requested group for {symbol}")
    result = pd.DataFrame(index=frame.index)
    result["source_ts_ms"] = _numeric(frame, "ts_millis", where=symbol).astype("int64")
    result["datetime"] = result["source_ts_ms"].map(_from_ms)
    result["date"] = result["datetime"].map(lambda value: pd.Timestamp(value.date()))
    if result["date"].duplicated().any():
        raise ValueError(f"Duplicate daily date for {symbol}")
    ordering = result["date"].argsort()
    result = result.loc[ordering].reset_index(drop=True)
    if set(result["date"]) != calendar_set:
        raise ValueError(f"Daily {'forward' if forward else 'raw'} dates do not exactly cover requested exchange days for {symbol}")
    for field in (*PRICES, "volume", "turnover"):
        result[field] = _numeric(frame.loc[ordering, field].reset_index(drop=True), field, where=symbol)
    _positive_prices(result, where=symbol)
    if (result["volume"] < 0).any() or (result["turnover"] < 0).any():
        raise ValueError(f"Negative volume/turnover for {symbol}")
    if ((result["volume"] == 0) != (result["turnover"] == 0)).any():
        raise ValueError(f"Zero volume/turnover disagree for {symbol}")
    if not forward:
        for field in PRICES:
            result[f"raw_{field}"] = result[field]
        result["raw_volume"] = result["volume"]
    return result


def _normalize_daily(raw: list[dict[str, Any]], forward: list[dict[str, Any]], symbol: str,
                     calendar: list[pd.Timestamp]) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_frame = _bar_frame(raw, symbol, set(calendar), forward=False)
    forward_frame = _bar_frame(forward, symbol, set(calendar), forward=True)
    if raw_frame["source_ts_ms"].tolist() != forward_frame["source_ts_ms"].tolist():
        raise ValueError(f"Raw/forward timestamp mismatch for {symbol}")
    base = float(forward_frame["close"].iloc[0])
    factor = forward_frame["close"].to_numpy(dtype=float) / base / raw_frame["raw_close"].to_numpy(dtype=float)
    if not np.isfinite(factor).all() or (factor <= 0).any():
        raise ValueError(f"Invalid observed forward/raw factor for {symbol}")
    output = pd.DataFrame({"symbol": symbol, "date": raw_frame["date"],
                           "factor": factor, "raw_volume": raw_frame["raw_volume"],
                           "turnover": raw_frame["turnover"],
                           "source_ts_ms": raw_frame["source_ts_ms"]})
    traded = (raw_frame["raw_volume"] > 0) & (raw_frame["turnover"] > 0)
    for field in PRICES:
        output[f"raw_{field}"] = raw_frame[f"raw_{field}"]
        output[field] = output[f"raw_{field}"] * factor
    output["volume"] = output["raw_volume"] / factor
    output["money"] = output["turnover"]
    output["vwap"] = (output["turnover"] / output["raw_volume"].replace(0, np.nan)) * factor
    output["change"] = output["raw_close"].pct_change(fill_method=None)
    output.loc[~traded, [*FEATURE_FIELDS]] = np.nan
    output = output[QLIB_COLUMNS]
    # The close is especially asserted to prevent double adjustment/code mixups.
    np.testing.assert_allclose(output.loc[traded, "close"],
                               forward_frame.loc[traded.to_numpy(), "close"] / base,
                               rtol=2e-14, atol=2e-14)
    for field in PRICES:
        np.testing.assert_allclose(output.loc[traded, field] / output.loc[traded, "factor"],
                                   output.loc[traded, f"raw_{field}"], rtol=2e-14, atol=2e-14)
    report = {"symbol": symbol, "rows": len(output), "valid_bars": int(traded.sum()),
              "untraded_source_bars_preserved_as_nan": int((~traded).sum()),
              "dates": [value.strftime("%Y-%m-%d") for value in output["date"]],
              "raw_price_identity_pass": True, "double_adjustment_check_pass": True,
              "factor_source": "observed raw none + observed forward prices; normalized at first forward close",
              "external_etf_adjustment_factor_used": False, "ex_adj_factor_used": False,
              "default_factor_one_used": False, "default_daily_factor_construct_used": False}
    return output, report


def _auxiliaries(raw_dir: Path, universe: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], dict[str, list[str]]]:
    master_rows: list[dict[str, Any]] = []
    nav_rows: list[dict[str, Any]] = []
    share_rows: list[dict[str, Any]] = []
    factor_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    missing = {"security_master": [], "nav": [], "share": []}
    universe_set = set(universe)
    master_seen: set[str] = set()
    nav_seen: set[str] = set()
    share_seen: set[str] = set()

    description_paths = sorted(raw_dir.glob("etf_description*.json"))
    if not description_paths:
        raise ValueError("Missing etf_description cache; no static metadata will be fabricated")
    for path in description_paths:
        wrapper = _read_wrapper(path)
        if wrapper["request"].get("tool") != "ft_v2_etf_description_all":
            continue
        sources.append(_source_entry(path, wrapper))
        for index, record in enumerate(_rows(wrapper["response"], name=path.name)):
            original = next((record.get(key) for key in ("symbol", "trade_code", "ts_code", "etf_code") if record.get(key)), None)
            if original is None:
                raise ValueError(f"security_master row lacks an identifier in {path.name}")
            symbol = _symbol(original)
            if symbol not in universe_set:
                continue  # A full-market description intentionally filtered by actual identifier.
            if symbol in master_seen:
                raise ValueError(f"Duplicate security master for {symbol}")
            master_seen.add(symbol)
            master_rows.append({**record, "instrument": symbol, "source_symbol": str(original),
                                "source_file": path.name, "source_row": index})

    for path in sorted(raw_dir.glob("etf_*.json")):
        wrapper = _read_wrapper(path)
        request = wrapper["request"]
        kind = _kind(request, path)
        tool = request.get("tool")
        args = request.get("args", {})
        if kind.startswith(("etf_day_batch_", "etf_forward_batch_", "etf_minute_60_")) or tool in {"ft_v1_time_trading_calendar", "ft_v2_etf_description_all"}:
            continue
        if kind.startswith("etf_nav_") and tool == "ft_v2_etf_net_value":
            identity = args.get("etf_code")
            symbol = _symbol(identity) if identity is not None else None
            if symbol is None or symbol not in universe_set:
                raise ValueError(f"NAV cache is absent or outside configured universe: {path.name}")
            records = _rows(wrapper["response"], name=path.name)
            if records:
                nav_seen.add(symbol)
            for record in records:
                trade_code = record.get("trade_code")
                if trade_code is None:
                    raise ValueError(f"NAV trade_code absent in {path.name}")
                _symbol(trade_code, allow_of=True)  # validates, but neither replaces nor guesses .OF
                if not record.get("nav_date"):
                    raise ValueError(f"NAV nav_date absent in {path.name}")
                _day(record["nav_date"])
                if record.get("publish_date") is not None:
                    _day(record["publish_date"])
                for field in ("unit_nav", "accumulated_nav", "adjustment_factor", "adjusted_unit_nav"):
                    if field in record and record[field] is not None:
                        _numeric(pd.DataFrame([record]), field, where=path.name)
                nav_rows.append({**record, "record_type": "nav", "instrument": symbol,
                                 "trade_code": str(trade_code), "source_file": path.name})
            sources.append(_source_entry(path, wrapper))
        elif kind.startswith("etf_share_") and tool == "ft_v2_etf_share":
            identity = args.get("etf_code")
            symbol = _symbol(identity) if identity is not None else None
            if symbol is None or symbol not in universe_set or args.get("stati_perd") != "日":
                raise ValueError(f"Share cache/identity/statistics period invalid: {path.name}")
            records = _rows(wrapper["response"], name=path.name)
            if records:
                share_seen.add(symbol)
            for record in records:
                if record.get("trade_date") is None:
                    raise ValueError(f"Share trade_date absent in {path.name}")
                _day(record["trade_date"])
                _numeric(pd.DataFrame([record]), "fund_share", where=path.name)
                share_rows.append({**record, "record_type": "share", "instrument": symbol,
                                   "source_file": path.name})
            sources.append(_source_entry(path, wrapper))
        elif kind.startswith("etf_factor_") and tool == "ft_v1_etf_adjust_factor":
            for record in _rows(wrapper["response"], name=path.name):
                factor_rows.append({**record, "diagnostic_only": True, "source_file": path.name})
            sources.append(_source_entry(path, wrapper))

    for key, observed in (("security_master", master_seen), ("nav", nav_seen), ("share", share_seen)):
        missing[key] = sorted(universe_set - observed)
    if any(missing.values()):
        raise ValueError(f"ETF auxiliary data does not cover full universe: {missing}")
    nav_share = pd.DataFrame([*nav_rows, *share_rows])
    identity_keys = []
    for record in [*nav_rows, *share_rows]:
        if record["record_type"] == "nav":
            key = ("nav", record["instrument"], record["trade_code"], _day_text(record["nav_date"]),
                   _day_text(record["publish_date"]) if record.get("publish_date") is not None else None)
        else:
            key = ("share", record["instrument"], record.get("trade_code") or record.get("etf_code"),
                   _day_text(record["trade_date"]), record.get("statistics_period"))
        identity_keys.append(key)
    if len(set(identity_keys)) != len(identity_keys):
        raise ValueError("Duplicate NAV/share source identities were not disambiguated")
    master = pd.DataFrame(master_rows).sort_values("instrument").reset_index(drop=True)
    diagnostics = pd.DataFrame(factor_rows)
    return master, nav_share, diagnostics, sources, missing


def _minutes(raw_dir: Path, universe: list[str], start: str, end: str,
             calendar: list[pd.Timestamp]) -> tuple[pd.DataFrame, list[dict], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    quality: dict[str, Any] = {symbol: {"request_windows": [], "bar_gap_count": 0,
                                        "missing_interval_slots_estimate": 0} for symbol in universe}
    cache_count = 0
    for path in sorted(raw_dir.glob("etf_minute_60_*.json")):
        wrapper = _read_wrapper(path)
        request = wrapper["request"]
        kind = _kind(request, path)
        if not kind.startswith("etf_minute_60_"):
            continue
        if request.get("tool") != "ft_v2_etf_minutes_batch":
            raise ValueError(f"Only v2 cached history is accepted for ETF minutes: {path.name}")
        args = request.get("args", {})
        if args.get("interval_value") != 60:
            raise ValueError(f"Non-60-minute ETF cache: {path.name}")
        symbols = _request_symbols(args, where=path.name)
        if not symbols.issubset(set(universe)):
            raise ValueError(f"Minute cache contains a different ETF universe: {path.name}")
        since, until = args.get("since_ts_millis"), args.get("until_ts_millis")
        if since is None or until is None or int(since) > int(until):
            raise ValueError(f"Invalid minute request window: {path.name}")
        since, until = int(since), int(until)
        lo, hi = _from_ms(since), _from_ms(until)
        if (hi.date() - lo.date()).days > 2:
            raise ValueError(f"Minute shard exceeds three natural days: {path.name}")
        groups = _groups(wrapper["response"], name=path.name)
        if any(symbol not in symbols for symbol, _ in groups):
            raise ValueError(f"Minute symbol/request mismatch: {path.name}")
        cache_count += 1
        sources.append(_source_entry(path, wrapper))
        expected_days = [_day_text(value) for value in calendar if lo.date() <= value.date() <= hi.date()]
        for symbol in symbols:
            quality[symbol]["request_windows"].append({"file": path.name, "since_ts_millis": since,
                                                        "until_ts_millis": until,
                                                        "expected_trading_days": expected_days})
        for symbol, items in groups:
            if len({int(item.get("ts_millis", -1)) for item in items}) != len(items):
                raise ValueError(f"Duplicate minute timestamps for {symbol}")
            ordinal = 0
            previous: pd.Timestamp | None = None
            previous_date: pd.Timestamp | None = None
            for item in sorted(items, key=lambda item: int(item.get("ts_millis", -1))):
                if item.get("ts_millis") is None:
                    raise ValueError(f"Minute bar lacks actual ts_millis for {symbol}")
                frame = pd.DataFrame([item])
                for key in ("symbol", "trade_code", "ts_code"):
                    if item.get(key) is not None and _symbol(item[key]) != symbol:
                        raise ValueError(f"Minute row identity differs from requested group for {symbol}")
                _positive_prices(frame, where=f"{symbol} minute")
                for field in ("volume", "turnover"):
                    values = _numeric(frame, field, where=f"{symbol} minute")
                    if (values < 0).any():
                        raise ValueError(f"Negative minute {field} for {symbol}")
                timestamp = _from_ms(item["ts_millis"])
                day = pd.Timestamp(timestamp.date())
                if day < _day(start) or day > _day(end) or day not in set(calendar):
                    raise ValueError(f"Minute bar outside requested exchange dates: {symbol} {timestamp}")
                open_ms = item.get("ts_millis_open")
                records.append({
                    **item, "symbol": symbol, "date": day, "datetime": timestamp,
                    "ts_millis": int(item["ts_millis"]),
                    "source_open_ts_ms": pd.NA if open_ms is None else int(open_ms),
                    "interval": 60, "source_file": path.name,
                })
                ordinal += 1
                if previous is not None and previous_date == day:
                    delta = int(item["ts_millis"]) - int(previous.value // 1_000_000)
                    if delta > 3_600_000:
                        quality[symbol]["bar_gap_count"] += 1
                        quality[symbol]["missing_interval_slots_estimate"] += delta // 3_600_000 - 1
                    if delta % 3_600_000:
                        quality[symbol].setdefault("non_hour_aligned_gap_count", 0)
                        quality[symbol]["non_hour_aligned_gap_count"] += 1
                previous, previous_date = timestamp, day
    columns = [*MINUTE_COLUMNS, *[key for row in records for key in row if key not in MINUTE_COLUMNS]]
    columns = list(dict.fromkeys(columns))
    minutes = pd.DataFrame(records, columns=columns)
    if not minutes.empty:
        minutes["source_open_ts_ms"] = minutes["source_open_ts_ms"].astype("Int64")
        minutes = minutes.sort_values(["symbol", "datetime"]).reset_index(drop=True)
        if minutes.duplicated(["symbol", "ts_millis"]).any():
            raise ValueError("Overlapping minute caches/duplicate timestamps are not silently deduplicated")
    for symbol in universe:
        observed = minutes.loc[minutes["symbol"] == symbol, "date"] if not minutes.empty else pd.Series(dtype="datetime64[ns]")
        requested = {day for window in quality[symbol]["request_windows"] for day in window["expected_trading_days"]}
        actual = {_day_text(day) for day in observed}
        quality[symbol].update({"observed_bars": int(len(observed)),
                                "missing_trading_day_count": len(requested - actual),
                                "missing_trading_days": sorted(requested - actual),
                                "expected_bars_are_not_fabricated": True})
    return minutes, sources, {"interval": 60, "time_zone": "Asia/Shanghai", "cached_batches": cache_count,
                             "status": "observed" if records else "empty_observation" if cache_count else "not_cached",
                             "rows": len(records), "symbols": quality,
                             "gap_definition": "gaps between observed same-day bars only; not an inferred exchange minute schedule",
                             "v4_realtime_backfill_used": False}


def _parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", compression="zstd", index=False)


def _artifact(path: Path, root: Path, *, rows: int, symbol: str | None = None) -> dict[str, Any]:
    value = {"file": str(path.relative_to(root)).replace("\\", "/"), "rows": rows, "sha256": sha256(path)}
    if symbol is not None:
        value["symbol"] = symbol
    return value


def _check_destination(raw: Path, staging: Path, allowed: set[str]) -> None:
    if raw == staging or staging.is_relative_to(raw) or raw.is_relative_to(staging):
        raise ValueError("ETF raw and staging directories must be disjoint")
    if not staging.exists():
        return
    if not staging.is_dir():
        raise ValueError("ETF staging target is not a directory")
    if (staging / "canonical.duckdb").exists():
        raise ValueError("Refusing to overwrite stock canonical.duckdb; use a separate ETF staging directory")
    manifest_path = staging / "manifest.json"
    existing = [p for p in staging.rglob("*") if p.is_file() and not p.name.startswith(".etf_build_")]
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("Cannot establish existing staging ownership") from exc
        if manifest.get("asset_type") != "etf":
            raise ValueError("Existing manifest is not an ETF dataset")
        # ``manifest.json`` is the ownership record, not an additional market
        # data artifact. ``files`` intentionally names payload files only.
        owned_payload_files = {row.get("file") for row in manifest.get("files", [])} | {"manifest.json"}
        if owned_payload_files != allowed:
            raise ValueError("Existing ETF manifest covers another schema/universe; refusing to leave stale artifacts")
    elif any(str(path.relative_to(staging)).replace("\\", "/") in allowed for path in existing):
        raise ValueError("Existing ETF-named artifacts have no ownership manifest; refusing to overwrite")


def stage_etf_snapshot(raw_dir: Path, staging: Path, universe: list[str], start: str, end: str) -> dict:
    """Stage an entirely validated ETF snapshot from immutable offline caches.

    Daily data must cover every configured symbol and every exchange day.
    Auxiliary NAV/share/master rows are preserved without substituting OF
    identities.  Minutes may cover a smaller *explicitly cached* window; their
    gaps are reported and never backfilled with imaginary history.
    """
    start, end = _day_text(start), _day_text(end)
    if _day(start) > _day(end):
        raise ValueError("ETF start must not be after end")
    if not universe:
        raise ValueError("ETF universe must not be empty")
    symbols = [_symbol(value) for value in universe]
    if len(set(symbols)) != len(symbols):
        raise ValueError("ETF universe contains duplicates or aliases of the same ETF")
    raw = Path(raw_dir).expanduser().resolve()
    destination = Path(staging).expanduser().resolve()
    if not raw.is_dir():
        raise FileNotFoundError(f"ETF raw directory does not exist: {raw}")
    if not list(raw.glob("etf_*batch*.json")) and (raw / "etf_raw").is_dir():
        raw = raw / "etf_raw"
    calendar, calendar_report = _calendar(raw, start, end)
    raw_by_symbol, forward_by_symbol, daily_sources = _daily_batches(raw, start, end)
    if set(raw_by_symbol) != set(symbols) or set(forward_by_symbol) != set(symbols):
        raise ValueError(f"Raw/forward ETF universe mismatch: expected {len(symbols)}, raw={len(raw_by_symbol)}, forward={len(forward_by_symbol)}")
    daily: dict[str, pd.DataFrame] = {}
    daily_quality = []
    for symbol in symbols:
        daily[symbol], report = _normalize_daily(raw_by_symbol[symbol], forward_by_symbol[symbol], symbol, calendar)
        daily_quality.append(report)
    master, nav_share, diagnostics, aux_sources, aux_missing = _auxiliaries(raw, symbols)
    minutes, minute_sources, minute_quality = _minutes(raw, symbols, start, end, calendar)

    allowed = {f"daily/{symbol.lower()}.parquet" for symbol in symbols} | {
        "security_master.parquet", "nav_share.parquet", "minutes.parquet",
        "factor_diagnostics.parquet", "manifest.json"}
    _check_destination(raw, destination, allowed)
    destination.mkdir(parents=True, exist_ok=True)
    temp = destination / f".etf_build_{uuid.uuid4().hex}.tmp"
    temp.mkdir()
    try:
        files: list[dict[str, Any]] = []
        for symbol in symbols:
            path = temp / "daily" / f"{symbol.lower()}.parquet"
            _parquet(daily[symbol], path)
            # Read back what was really persisted, not just the in-memory frame.
            check = pd.read_parquet(path)
            if check.columns.tolist() != QLIB_COLUMNS or len(check) != len(daily[symbol]):
                raise ValueError(f"ETF daily readback schema differs for {symbol}")
            if check["symbol"].tolist() != [symbol] * len(check) or check["date"].duplicated().any():
                raise ValueError(f"ETF symbol/date readback failed for {symbol}")
            pd.testing.assert_frame_equal(check, daily[symbol], check_dtype=False, check_exact=False,
                                          rtol=1e-12, atol=1e-12)
            files.append(_artifact(path, temp, rows=len(check), symbol=symbol))
        auxiliaries = (("security_master", master), ("nav_share", nav_share),
                       ("minutes", minutes), ("factor_diagnostics", diagnostics))
        for name, frame in auxiliaries:
            path = temp / f"{name}.parquet"
            _parquet(frame, path)
            _ = pd.read_parquet(path)
            files.append(_artifact(path, temp, rows=len(frame)))
        calendar_path = _calendar_paths(raw)[0]
        all_sources = {"calendar": _source_entry(calendar_path, _read_wrapper(calendar_path)),
                       "daily_forward": daily_sources, "auxiliary": aux_sources, "minutes": minute_sources}
        source_entries = [all_sources["calendar"], *daily_sources, *aux_sources, *minute_sources]
        source_times = [entry["fetched_at"] for entry in source_entries if entry.get("fetched_at")]
        manifest = {
            "schema_version": RESEARCH_SCHEMA_VERSION,
            "asset_type": "etf",
            "universe": symbols,
            "universe_kind": "explicit_static_universe_not_pit",
            "start_date": start,
            "end_date": end,
            "time_zone": "Asia/Shanghai",
            "calendar": calendar_report,
            "qlib_fields": list(FEATURE_FIELDS),
            "daily_artifact_columns": QLIB_COLUMNS,
            "factor_definition": "(forward_close / first_forward_close) / raw_close; Qlib price = raw price * factor; zero-volume row features = NaN",
            "files": files,
            "raw_sources": all_sources,
            "source_as_of": max(source_times) if source_times else None,
            "source_as_of_definition": "latest request.fetched_at in actual caches; not a fabricated staging time",
            "quality": {
                "daily": {"complete_symbol_coverage": True,
                          "symbols": daily_quality,
                          "external_etf_adjustment_factor_used": False,
                          "ex_adj_factor_used": False,
                          "default_factor_one_used": False,
                          "daily_factor_formula_construct_used": False},
                "security_master": {"rows": len(master), "source_rows_only": True},
                "nav_share": {"rows": len(nav_share), "of_identity_preserved": True,
                               "publish_date_preserved_if_present": True,
                               "nav_adjustment_factor_used_as_qlib_factor": False,
                               "coverage_required": aux_missing},
                "minutes": minute_quality,
                "factor_diagnostics": {"rows": len(diagnostics), "used_for_qlib_factor": False},
                "no_empty_bar_zero_fill": True,
                "no_history_fabrication": True,
                "daily_one_file_per_symbol": True,
            },
            "warnings": [
                "Static configured ETF universe is not historical PIT membership.",
                "Zero-volume source rows retain raw fields; Qlib numeric features are NaN, never zero-filled.",
                "Minutes are only explicit v2 cache observations; missing history is quality metadata, not backfilled data.",
                "NAV .OF identity and publish_date remain source facts; this layer performs no PIT availability inference.",
            ],
        }
        atomic_json(temp / "manifest.json", manifest)
        for relative in allowed:
            source = temp / relative
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)
    except BaseException:
        if temp.parent == destination and temp.name.startswith(".etf_build_"):
            shutil.rmtree(temp)
        raise
    return {"daily": daily, "nav_share": nav_share, "minutes": minutes,
            "security_master": master, "factor_diagnostics": diagnostics, "manifest": manifest}


__all__ = ["stage_etf_snapshot"]
