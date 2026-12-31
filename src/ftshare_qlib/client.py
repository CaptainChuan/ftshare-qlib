"""Read-only FTShare HTTP transport for the community Qlib adapter.

The transport deliberately reuses the publicly installed :mod:`ftshare`
package for HTTP, response decoding, pagination primitives, endpoint
validation, the SDK default base URL and the ``FTSHARE_API_KEY`` header
contract.  It only adds the adapter's immutable raw-cache contract.  No API
key, request headers or SDK response error body is ever serialized to disk.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from copy import copy, deepcopy
from pathlib import Path
from typing import Any

from .io import atomic_json, sha256

TZ = dt.timezone(dt.timedelta(hours=8))
CN = "Asia/Shanghai"
WINDOW_MS_MAX = 366 * 24 * 3600 * 1000
CALENDAR_PATH = "api/v1/market/data/time/trading-calendar"
DAILY_BATCH_PATH = "api/v2/market/data/stock-candlesticks/batch"
ETF_DAILY_BATCH_PATH = "api/v2/market/data/etf-candlesticks/batch"
ETF_FACTOR_PATH = "api/v1/market/data/etf-adjust-factor"
ETF_NAV_PATH = "api/v2/market/data/etf-net-value"
ETF_SHARE_PATH = "api/v2/market/data/etf-share"
ETF_MINUTE_BATCH_PATH = "api/v2/market/data/etf_minutes/batch"
ETF_DESCRIPTION_PATH = "api/v2/market/data/etf-description-all"
DAY_MS = 86_400_000


def sdk_base_url() -> str:
    """Return the public SDK's current base URL (including its env overrides)."""
    try:
        import ftshare
    except Exception as exc:  # pragma: no cover - environment-specific
        raise MCPError("The public 'ftshare' package is unavailable") from None
    return str(ftshare.get_base_url())


def __getattr__(name: str) -> Any:
    # Backward-compatible name for callers that imported the old constant.
    # It is resolved lazily from the installed SDK, never from a hard-coded
    # private gateway.
    if name == "DEFAULT_ENDPOINT":
        return sdk_base_url()
    raise AttributeError(name)


def _normalize_explicit_endpoint(endpoint: str) -> str:
    value = str(endpoint).strip()
    if not value:
        raise ValueError("endpoint must not be empty")
    if not value.startswith(("https://", "http://")):
        raise ValueError("endpoint must be an http(s) URL")
    return value.rstrip("/") + "/"


def _safe_error(exc: BaseException) -> str:
    """Describe an SDK failure without exposing response bodies or secrets."""
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if status is not None:
        return f"{name}(HTTP {status})"
    code = getattr(exc, "code", None)
    if code is not None:
        return f"{name}(code {code})"
    return name


def _csv_symbols(value: Any, normalizer: Any) -> str:
    """Serialize batch symbols the way the public SDK's batch methods do."""
    if isinstance(value, str):
        items = [item for item in value.split(",") if item]
    else:
        items = list(value)
    return ",".join(normalizer(item) for item in items)


def ms(day: str) -> int:
    """Return Beijing-midnight Unix milliseconds for ``YYYYMMDD``/ISO input."""
    text = day_str(day)
    return int(dt.datetime.strptime(text, "%Y%m%d").replace(tzinfo=TZ).timestamp() * 1000)


def day_str(value: Any) -> str:
    """Normalize a date-like value to its first eight digits."""
    text = str(value).strip().replace("-", "").replace("/", "")
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) < 8:
        raise ValueError(f"Expected YYYYMMDD date, got {value!r}")
    return digits[:8]


def date_of(milliseconds: int) -> dt.date:
    """Convert Unix milliseconds to a Beijing calendar date."""
    return dt.datetime.fromtimestamp(int(milliseconds) / 1000, TZ).date()


class MCPError(RuntimeError):
    """Stable adapter error that never includes the API key or SDK body."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _api_symbol(symbol: Any) -> str:
    """Map Qlib ``SH600519``/``SZ000001`` to FTShare ``600519.SH`` form."""
    text = str(symbol).strip().upper()
    if len(text) == 8 and text[:2] in {"SH", "SZ"} and text[2:].isdigit():
        return f"{text[2:]}.{text[:2]}"
    if "." in text:
        return text
    return text


def _canonical_symbol(symbol: Any) -> str:
    text = _api_symbol(symbol)
    if "." not in text:
        return text
    code, market = text.rsplit(".", 1)
    short_market = {"XSHG": "SH", "XSHE": "SZ", "BJSE": "BJ"}.get(market, market)
    return f"{code}.{short_market}"


def _etf_symbol(symbol: Any) -> str:
    """Validate an ETF symbol and normalize its suffix for reproducible calls."""
    normalized = _canonical_symbol(symbol)
    if "." not in normalized:
        raise ValueError(f"ETF symbol needs an exchange suffix: {symbol!r}")
    code, market = normalized.rsplit(".", 1)
    if len(code) != 6 or not code.isdigit() or market not in {"SH", "SZ"}:
        raise ValueError(f"Unsupported ETF symbol: {symbol!r}")
    return normalized


def _safe_code(symbol: Any) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in _etf_symbol(symbol))


def _response_data(response: Any, tool: str) -> Any:
    if not isinstance(response, dict) or response.get("code") not in (0, "0", 200, "200") or "data" not in response:
        raise MCPError(f"Unrecognized or failed ETF API response for {tool}")
    return response["data"]


def _validate_etf_batch(response: dict[str, Any], args: dict[str, Any]) -> None:
    data = _response_data(response, "ETF candlesticks")
    if not isinstance(data, list):
        raise MCPError("ETF candlesticks response is not a symbol/item list")
    expected = [_canonical_symbol(symbol) for symbol in args.get("symbols", [])]
    if not expected or len(set(expected)) != len(expected):
        raise MCPError("ETF candlesticks request has missing or duplicate symbols")
    try:
        since = int(args["since_ts_millis"])
        until = int(args["until_ts_millis"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MCPError("ETF candlesticks request has invalid timestamps") from exc
    if since < 0 or since > until:
        raise MCPError("ETF candlesticks request has reversed timestamps")
    actual: dict[str, list[dict[str, Any]]] = {}
    for group in data:
        if not isinstance(group, dict) or not isinstance(group.get("symbol"), str) or not isinstance(group.get("items"), list):
            raise MCPError("ETF candlesticks group is missing symbol/items")
        symbol = _canonical_symbol(group["symbol"])
        if symbol in actual:
            raise MCPError("ETF candlesticks response contains duplicate symbol groups")
        rows = group["items"]
        try:
            if group.get("total") is not None and int(group["total"]) != len(rows):
                raise MCPError("ETF candlesticks group total disagrees with its items")
            for row in rows:
                required = {"ts_millis_open", "ts_millis", "open", "high", "low", "close", "volume", "turnover"}
                if not isinstance(row, dict) or not required.issubset(row):
                    raise MCPError("ETF candlesticks item is missing timestamps or OHLCV fields")
                opened, closed = int(row["ts_millis_open"]), int(row["ts_millis"])
                if not (since <= opened <= until and since <= closed <= until):
                    raise MCPError("ETF candlesticks item contains an invalid or out-of-window timestamp")
        except (TypeError, ValueError) as exc:
            raise MCPError("ETF candlesticks response contains invalid numeric fields") from exc
        actual[symbol] = rows
    if set(actual) != set(expected):
        raise MCPError("ETF candlesticks response does not cover every requested symbol")


def _validate_etf_page(response: dict[str, Any], tool: str) -> None:
    data = _response_data(response, tool)
    if not isinstance(data, dict):
        raise MCPError(f"ETF paginated response is not an object for {tool}")
    rows, _ = _rows_and_page(response)
    if rows is None or not all(isinstance(row, dict) for row in rows):
        raise MCPError(f"ETF paginated response has no recognizable rows for {tool}")
    required = {
        "ft_v1_etf_adjust_factor": {"trade_date", "adj_factor"},
        "ft_v2_etf_net_value": {"trade_code", "publish_date", "nav_date", "unit_nav", "accumulated_nav"},
        "ft_v2_etf_share": {"fund_share", "statistics_period", "trade_date"},
    }[tool]
    if any(not required.issubset(row) for row in rows):
        raise MCPError(f"ETF source fields are incomplete for {tool}")
    if tool == "ft_v2_etf_net_value":
        identities = [(row["trade_code"], row["nav_date"], row["publish_date"]) for row in rows]
    elif tool == "ft_v2_etf_share":
        identities = [(row.get("trade_code"), row["trade_date"], row["statistics_period"]) for row in rows]
    else:
        identities = [(row.get("symbol", row.get("trade_code")), row["trade_date"]) for row in rows]
    if len(set(identities)) != len(identities):
        raise MCPError(f"ETF paginated response contains duplicate source records for {tool}")


def _validate_etf_description(response: dict[str, Any]) -> None:
    _response_data(response, "ft_v2_etf_description_all")
    rows, _ = _rows_and_page(response)
    if rows is None or not all(isinstance(row, dict) and row.get("symbol") for row in rows):
        raise MCPError("ETF description response is missing symbol records")
    symbols = [_canonical_symbol(row["symbol"]) for row in rows]
    if len(symbols) != len(set(symbols)):
        raise MCPError("ETF description response contains duplicate symbols")


def _validate_etf_response(tool: str, args: dict[str, Any], response: dict[str, Any]) -> None:
    if tool in {"ft_v2_etf_candlesticks_batch", "ft_v2_etf_minutes_batch"}:
        _validate_etf_batch(response, args)
    elif tool in {"ft_v1_etf_adjust_factor", "ft_v2_etf_net_value", "ft_v2_etf_share"}:
        _validate_etf_page(response, tool)
    elif tool == "ft_v2_etf_description_all":
        _validate_etf_description(response)


def _bar_coverage(record: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    result = {}
    for group in record["response"]["data"]:
        times = [int(row["ts_millis"]) for row in group["items"]]
        if len(times) != len(set(times)):
            raise MCPError("ETF daily response contains duplicate bar timestamps")
        result[_canonical_symbol(group["symbol"])] = tuple(sorted(times))
    return result


def _as_response(payload: Any) -> dict[str, Any]:
    """Normalize SDK raw output so callers can always use ``response['data']``."""
    if isinstance(payload, dict) and "data" in payload:
        return payload
    if isinstance(payload, dict) and ("records" in payload or "items" in payload):
        return {"code": 0, "message": "success", "data": payload}
    return {"code": 0, "message": "success", "data": payload}


def _rows_and_page(response: dict[str, Any]) -> tuple[list[Any] | None, dict[str, Any]]:
    data = response.get("data")
    if isinstance(data, list):
        metadata = response.get("metadata") if isinstance(response, dict) else None
        pagination = metadata.get("pagination", {}) if isinstance(metadata, dict) else {}
        if not isinstance(pagination, dict):
            pagination = {}
        return data, {
            "page": int(pagination.get("page", 1) or 1),
            "page_size": int(pagination["page_size"]) if pagination.get("page_size") is not None else None,
            "pages": int(pagination["pages"]) if pagination.get("pages") is not None else None,
            "total": int(pagination["total"]) if pagination.get("total") is not None else None,
        }
    if not isinstance(data, dict):
        return None, {}
    rows = data.get("records")
    if not isinstance(rows, list):
        rows = data.get("items")
    if not isinstance(rows, list):
        return None, {}
    page = data.get("pageNum", data.get("page", 1))
    page_size = data.get("pageSize", data.get("page_size"))
    pages = data.get("pages", data.get("total_pages"))
    total = data.get("total", data.get("total_items"))
    return rows, {
        "page": int(page or 1),
        "page_size": int(page_size) if page_size is not None else None,
        "pages": int(pages) if pages is not None else None,
        "total": int(total) if total is not None else None,
    }


def _has_more(response: dict[str, Any], rows: list[Any], page_info: dict[str, Any]) -> bool:
    metadata = response.get("metadata") if isinstance(response, dict) else None
    pagination = metadata.get("pagination", {}) if isinstance(metadata, dict) else {}
    if isinstance(pagination, dict) and pagination.get("has_more") is not None:
        return bool(pagination.get("has_more"))
    pages = page_info.get("pages")
    page = page_info.get("page", 1)
    if pages is not None:
        return page < pages
    total = page_info.get("total")
    size = page_info.get("page_size")
    return bool(total is not None and size and page * size < total)


def _merge_pages(first: dict[str, Any], pages: list[dict[str, Any]]) -> dict[str, Any]:
    if len(pages) == 1:
        return first
    rows: list[Any] = []
    for page in pages:
        page_rows, _ = _rows_and_page(page)
        if page_rows:
            rows.extend(page_rows)
    merged = deepcopy(first)
    data = merged.get("data")
    if isinstance(data, dict):
        if "items" in data and "records" not in data:
            data["items"] = rows
        else:
            data["records"] = rows
        data["pageNum"] = 1
        data["page"] = 1
        data["pages"] = 1
        data["total"] = len(rows)
        data["total_items"] = len(rows)
        if "total_pages" in data:
            data["total_pages"] = 1
    else:
        merged["data"] = rows
    metadata = merged.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("pagination"), dict):
        metadata["pagination"].update({"page": 1, "pages": 1, "total": len(rows), "returned": len(rows), "has_more": False})
    return merged


class FtShareClient:
    """Small read-only FTShare SDK wrapper with request-keyed raw caching."""

    def __init__(
        self,
        raw_dir: Path,
        endpoint: str | None = None,
        workers: int = 4,
        *,
        session: Any | None = None,
        sdk_client: Any | None = None,
        timeout: float = 60,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        # ``None`` means: let the installed SDK choose its default (or its
        # FTSHARE_BASE_URL override).  Only an explicit user value is passed on.
        self.endpoint = _normalize_explicit_endpoint(endpoint) if endpoint is not None else None
        self.workers = max(1, int(workers))
        self.timeout = float(timeout)
        self.key = os.environ.get("FTSHARE_API_KEY", "")
        self._session = session
        self._sdk_client = sdk_client
        self.events: list[dict[str, Any]] = []

    def _build_sdk(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        try:
            from ftshare.client import FtshareClient
        except Exception:  # pragma: no cover - environment-specific
            raise MCPError("The public 'ftshare' package is unavailable; install ftshare==1.0.25") from None
        options: dict[str, Any] = {"timeout": self.timeout, "session": self._session}
        if self.endpoint is not None:
            options["base_url"] = self.endpoint
        if self.key:
            # The public SDK turns api_key into the FTSHARE_API_KEY header.
            options["api_key"] = self.key
        try:
            self._sdk_client = FtshareClient(**options)
        except Exception as exc:
            raise MCPError(f"Could not initialize FTShare SDK: {_safe_error(exc)}") from None
        return self._sdk_client

    def _sdk_call(self, tool: str, args: dict[str, Any], page: int | None = None, page_size: int | None = None) -> dict[str, Any]:
        sdk = self._build_sdk()
        call_args = dict(args)
        if page is not None:
            call_args["page"] = page

        if tool == "ft_v1_time_trading_calendar":
            # Use the public SDK transport directly rather than creating a
            # second HTTP client.
            return _as_response(sdk.get(CALENDAR_PATH, raw=True, **call_args))

        if tool in {"ft_v1_stock_adjust_factor", "stock_adjust_factor"}:
            if "symbol" in call_args:
                call_args["symbol"] = _api_symbol(call_args["symbol"])
            # The public SDK route honors page/page_size; keep the adapter's
            # existing page cap and never pass the old offset/limit controls.
            requested = page_size or call_args.pop("page_size", 50) or 50
            call_args.pop("limit", None)
            call_args.pop("offset", None)
            call_args["page"] = int(call_args.pop("page", 1) or 1)
            call_args["page_size"] = min(int(requested), 50)
            return _as_response(sdk.stock_adjust_factor(raw=True, **call_args))

        if tool in {"ft_v2_stock_candlesticks_batch", "stock_candlesticks_batch"}:
            if "symbols" in call_args:
                # The public SDK's batch methods serialize list symbols as a
                # comma-separated query value; mirror that on the raw transport.
                call_args["symbols"] = _csv_symbols(call_args["symbols"], _api_symbol)
            return _as_response(sdk.get(DAILY_BATCH_PATH, raw=True, **call_args))

        if tool in {"ft_v2_etf_candlesticks_batch", "ft_v2_etf_minutes_batch"}:
            if "symbols" not in call_args or not call_args["symbols"]:
                raise MCPError(f"ETF symbols are required for {tool}")
            call_args["symbols"] = _csv_symbols(call_args["symbols"], _etf_symbol)
            path = ETF_DAILY_BATCH_PATH if tool == "ft_v2_etf_candlesticks_batch" else ETF_MINUTE_BATCH_PATH
            return _as_response(sdk.get(path, raw=True, **call_args))

        if tool == "ft_v1_stk_limit":
            call_args["symbol"] = _etf_symbol(call_args.get("symbol", ""))
            if call_args.get("instrument_type", "etf") != "etf":
                raise MCPError("This execution-limit helper is only for declared ETF instruments")
            call_args.pop("offset", None)
            call_args.pop("limit", None)
            call_args["page"] = int(call_args.pop("page", page or 1) or 1)
            call_args["page_size"] = min(int(page_size or call_args.pop("page_size", 500) or 500), 500)
            return _as_response(sdk.stk_limit(raw=True, **call_args))

        if tool in {"ft_v1_etf_adjust_factor", "ft_v2_etf_net_value", "ft_v2_etf_share", "ft_v2_etf_description_all"}:
            caps = {
                "ft_v1_etf_adjust_factor": 2000,
                "ft_v2_etf_net_value": 200,
                "ft_v2_etf_share": 200,
                "ft_v2_etf_description_all": 50,
            }
            cap = caps[tool]
            requested = page_size if page_size is not None else call_args.pop("page_size", cap)
            size = int(cap if requested is None else requested)
            if size < 1:
                raise MCPError(f"Invalid ETF page_size for {tool}")
            # Unlike the older registry, these real HTTP routes honor page/page_size.
            # Never pass offset/limit to the ETF routes: they are stock-style controls.
            call_args.pop("offset", None)
            call_args.pop("limit", None)
            current = int(call_args.pop("page", 1) or 1)
            if current < 1:
                raise MCPError(f"Invalid ETF page for {tool}")
            call_args["page"] = current
            call_args["page_size"] = min(size, cap)
            if "symbol" in call_args:
                call_args["symbol"] = _etf_symbol(call_args["symbol"])
            if "etf_code" in call_args:
                call_args["etf_code"] = _etf_symbol(call_args["etf_code"])
            if tool == "ft_v1_etf_adjust_factor":
                return _as_response(sdk.etf_adjust_factor(raw=True, **call_args))
            paths = {
                "ft_v2_etf_net_value": ETF_NAV_PATH,
                "ft_v2_etf_share": ETF_SHARE_PATH,
                "ft_v2_etf_description_all": ETF_DESCRIPTION_PATH,
            }
            return _as_response(sdk.get(paths[tool], raw=True, **call_args))

        raise MCPError(f"Unsupported SDK tool: {tool}")

    def _cache_path(self, kind: str, tool: str, args: dict[str, Any], all_pages: bool) -> Path:
        request = {"kind": kind, "tool": tool, "args": _jsonable(args), "all_pages": bool(all_pages)}
        digest = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
        safe_kind = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in kind)
        return self.raw_dir / f"{safe_kind}__{digest}.json"

    def fetch(self, kind: str, tool: str, args: dict, all_pages: bool = False, refresh: bool = False):
        """Fetch through FTShare SDK, atomically cache, and return request+response."""
        args = _jsonable(dict(args))
        path = self._cache_path(kind, tool, args, all_pages)
        if path.exists() and not refresh:
            record = json.loads(path.read_text(encoding="utf-8"))
            _validate_etf_response(tool, args, record.get("response"))
            event = {"kind": kind, "tool": tool, "cached": True, "file": path.name, "sha256": sha256(path)}
            if getattr(self, "_cache_namespace", None):
                event["directory"] = self._cache_namespace
            self.events.append(event)
            return record

        started = dt.datetime.now(TZ).isoformat()
        # Progress only: never include headers, tokens, URLs or response payloads.
        print(f"FtShare request: {kind} / {tool}", flush=True)
        try:
            first = self._sdk_call(tool, args)
            pages = [first]
            rows, page_info = _rows_and_page(first)
            expected_total = page_info.get("total")
            if all_pages and rows is not None:
                page = int(page_info.get("page", 1) or 1)
                while _has_more(pages[-1], rows, {**page_info, "page": page}):
                    reported = page_info.get("page")
                    if reported is not None and int(reported) != page:
                        raise MCPError(f"Pagination page mismatch for {kind}: requested {page}, server reported {reported}")
                    page += 1
                    if page > 10000:
                        raise MCPError(f"Pagination exceeded safety limit for {kind}")
                    # The server cap may be smaller than the requested factor limit.
                    # Its own pageSize is the only valid next-page offset step.
                    next_page = self._sdk_call(tool, args, page=page, page_size=page_info.get("page_size"))
                    pages.append(next_page)
                    rows, page_info = _rows_and_page(next_page)
                    if rows is None:
                        raise MCPError(f"Paginated response changed shape for {kind}")
                response = _merge_pages(first, pages)
            else:
                response = first
            if all_pages and expected_total is not None:
                merged_rows, _ = _rows_and_page(response)
                if merged_rows is None or len(merged_rows) != expected_total:
                    raise MCPError(f"Paginated response did not contain all {expected_total} rows for {kind}")
            _validate_etf_response(tool, args, response)
        except MCPError:
            raise
        except Exception as exc:
            # Do not write a cache file on transport, SDK validation, or API errors.
            # Public SDK exceptions embed response bodies/URLs in their text;
            # keep only the exception type and optional status/business code.
            raise MCPError(f"FTShare request failed for {kind}: {_safe_error(exc)}") from None

        record = {
            "request": {
                "kind": kind,
                "tool": tool,
                "args": args,
                "all_pages": bool(all_pages),
                "fetched_at": started,
                "source": "FTShare HTTP API via ftshare-python-sdk",
            },
            "response": response,
        }
        atomic_json(path, record)
        row_count = 0
        groups = None
        if tool in {"ft_v2_etf_candlesticks_batch", "ft_v2_etf_minutes_batch"}:
            groups = len(response["data"])
            row_count = sum(len(group["items"]) for group in response["data"])
        else:
            rows, _ = _rows_and_page(response)
            row_count = len(rows) if rows is not None else 1
        event = {
            "kind": kind,
            "tool": tool,
            "cached": False,
            "file": path.name,
            "sha256": sha256(path),
            "fetched_at": started,
            "rows": row_count,
        }
        if groups is not None:
            event["groups"] = groups
        if getattr(self, "_cache_namespace", None):
            event["directory"] = self._cache_namespace
        self.events.append(event)
        return record

    def gather(self, universe: list[str], start: str, end: str, refresh: bool = False, forward_samples: list[str] | None = None, max_samples: int = 3) -> dict:
        """Fetch calendar, ≤20-symbol daily batches, adjustment factors, and optional forward samples."""
        if not universe:
            raise ValueError("universe must not be empty")
        if len(set(universe)) != len(universe):
            raise ValueError("universe contains duplicate symbols")
        start_day, end_day = day_str(start), day_str(end)
        self.fetch("calendar", "ft_v1_time_trading_calendar", {"market": "cn", "start_date": int(start_day), "end_date": int(end_day)}, refresh=refresh)
        since_ms = ms(start_day)
        until_ms = ms(end_day) + 86_400_000 - 1
        if until_ms - since_ms > WINDOW_MS_MAX:
            raise ValueError("Single daily request is limited to about 12 calendar months; split the window explicitly")

        batches = [universe[i : i + 20] for i in range(0, len(universe), 20)]
        for i, symbols in enumerate(batches):
            self.fetch(
                f"day_batch_{i:03d}",
                "ft_v2_stock_candlesticks_batch",
                {
                    "symbols": [_api_symbol(symbol) for symbol in symbols],
                    "interval_unit": "day",
                    "adjust_kind": "none",
                    "since_ts_millis": since_ms,
                    "until_ts_millis": until_ms,
                    "limit": 400,
                },
                refresh=refresh,
            )
        for symbol in universe:
            self.fetch(
                f"factor_{symbol}",
                "ft_v1_stock_adjust_factor",
                {"symbol": _api_symbol(symbol), "start_date": start_day, "end_date": end_day, "page_size": 2000},
                all_pages=True,
                refresh=refresh,
            )

        samples = list(forward_samples or [])[:max(1, min(int(max_samples), 20))]
        if samples:
            self.fetch(
                "forward_batch_001",
                "ft_v2_stock_candlesticks_batch",
                {
                    "symbols": [_api_symbol(symbol) for symbol in samples],
                    "interval_unit": "day",
                    "adjust_kind": "forward",
                    "since_ts_millis": since_ms,
                    "until_ts_millis": until_ms,
                    "limit": 400,
                },
                refresh=refresh,
            )
        return {"events": list(self.events)}

    def gather_etf(
        self,
        universe: list[str],
        start: str,
        end: str,
        minute_start: str | None = None,
        minute_end: str | None = None,
        refresh: bool = False,
    ) -> dict:
        """Fetch the complete ETF research inputs without touching stock caches.

        The calendar retains the stock/root cache contract. All other ETF raw
        records live only in ``<raw_dir>/etf_raw`` through a shallow transport
        view sharing the SDK session and the event list. Raw and forward daily
        calls have identical universes and UTC+8 windows; no sampled forward
        option is accepted. ETF minutes are explicitly requested in at most
        three-calendar-day chunks and always use historical 60-minute bars.
        """
        if not universe:
            raise ValueError("universe must not be empty")
        symbols = [_etf_symbol(symbol) for symbol in universe]
        if len(set(symbols)) != len(symbols):
            raise ValueError("universe contains duplicate ETF symbols")
        start_day, end_day = day_str(start), day_str(end)
        if start_day > end_day:
            raise ValueError("start must not be after end")
        if (minute_start is None) != (minute_end is None):
            raise ValueError("minute_start and minute_end must be supplied together")
        if minute_start is not None:
            first_minute_day, last_minute_day = day_str(minute_start), day_str(minute_end)
            if first_minute_day > last_minute_day:
                raise ValueError("minute_start must not be after minute_end")
        since_ms = ms(start_day)
        until_ms = ms(end_day) + DAY_MS - 1
        if until_ms - since_ms > WINDOW_MS_MAX:
            raise ValueError("Single daily request is limited to about 12 calendar months; split the window explicitly")

        calendar = self.fetch(
            "calendar",
            "ft_v1_time_trading_calendar",
            {"market": "cn", "start_date": int(start_day), "end_date": int(end_day)},
            refresh=refresh,
        )
        etf_client = copy(self)
        etf_client.raw_dir = self.raw_dir / "etf_raw"
        etf_client.events = self.events
        etf_client._cache_namespace = "etf_raw"
        batches = [symbols[i : i + 20] for i in range(0, len(symbols), 20)]

        description = etf_client.fetch(
            "etf_description",
            "ft_v2_etf_description_all",
            {"page": 1, "page_size": 50},
            all_pages=True,
            refresh=refresh,
        )
        known_symbols = {
            _canonical_symbol(row["symbol"])
            for row in _rows_and_page(description["response"])[0] or []
        }
        if not set(symbols).issubset(known_symbols):
            raise MCPError("ETF description snapshot does not cover the requested universe")

        for i, batch in enumerate(batches):
            common = {
                "symbols": batch,
                "interval_unit": "day",
                "since_ts_millis": since_ms,
                "until_ts_millis": until_ms,
                "limit": 400,
            }
            raw = etf_client.fetch(
                f"etf_day_batch_{i:03d}",
                "ft_v2_etf_candlesticks_batch",
                {**common, "adjust_kind": "none"},
                refresh=refresh,
            )
            forward = etf_client.fetch(
                f"etf_forward_batch_{i:03d}",
                "ft_v2_etf_candlesticks_batch",
                {**common, "adjust_kind": "forward"},
                refresh=refresh,
            )
            if _bar_coverage(raw) != _bar_coverage(forward):
                raise MCPError(f"ETF forward bars do not pair with raw bars for batch {i:03d}")

        for symbol in symbols:
            etf_client.fetch(
                f"etf_factor_{_safe_code(symbol)}",
                "ft_v1_etf_adjust_factor",
                {"symbol": symbol, "start_date": start_day, "end_date": end_day, "page_size": 2000},
                all_pages=True,
                refresh=refresh,
            )
            etf_client.fetch(
                f"etf_nav_{_safe_code(symbol)}",
                "ft_v2_etf_net_value",
                {"etf_code": symbol, "start_date": int(start_day), "end_date": int(end_day), "page_size": 200},
                all_pages=True,
                refresh=refresh,
            )
            etf_client.fetch(
                f"etf_share_{_safe_code(symbol)}",
                "ft_v2_etf_share",
                {
                    "etf_code": symbol,
                    "stati_perd": "日",
                    "start_date": int(start_day),
                    "end_date": int(end_day),
                    "page_size": 200,
                },
                all_pages=True,
                refresh=refresh,
            )

        if minute_start is not None:
            shard = 0
            current = dt.datetime.strptime(first_minute_day, "%Y%m%d").date()
            last = dt.datetime.strptime(last_minute_day, "%Y%m%d").date()
            while current <= last:
                chunk_end = min(current + dt.timedelta(days=2), last)
                chunk_since = int(dt.datetime.combine(current, dt.time(), tzinfo=TZ).timestamp() * 1000)
                chunk_until = int(dt.datetime.combine(chunk_end, dt.time(), tzinfo=TZ).timestamp() * 1000) + DAY_MS - 1
                for batch in batches:
                    etf_client.fetch(
                        f"etf_minute_60_{shard:03d}",
                        "ft_v2_etf_minutes_batch",
                        {
                            "symbols": batch,
                            "since_ts_millis": chunk_since,
                            "until_ts_millis": chunk_until,
                            "interval_value": 60,
                            "adjust_kind": "none",
                        },
                        refresh=refresh,
                    )
                    shard += 1
                current += dt.timedelta(days=3)
        return {"events": list(self.events), "calendar": calendar}
