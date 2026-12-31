"""Auditable daily and 60-minute features for the FTShare ETF adapter.

The functions in this module deliberately use only observed bars.  They do not
create suspended bars, synthesise minute data, or derive order-book/L2 fields.
All timestamps used for grouping are naive Asia/Shanghai calendar timestamps;
source millisecond timestamps are converted from UTC before the session day is
assigned.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


SCHEMA_VERSION = "ftshare-features-1.0"
INDEX_NAMES = ["instrument", "datetime"]
SESSION_TIME_ZONE = "Asia/Shanghai"
EXPECTED_60_MINUTE_BARS = 4


DAY_DEFINITIONS: dict[str, dict[str, str]] = {
    "close": {"unit": "Qlib-normalised price", "definition": "Input Qlib close; never divided by NAV."},
    "raw_close": {"unit": "CNY per fund unit", "definition": "Observed unadjusted close."},
    "raw_volume": {"unit": "fund units", "definition": "Observed unadjusted volume; missing is not zero."},
    "turnover": {"unit": "CNY", "definition": "Observed daily traded amount."},
    "ret_1": {"unit": "ratio", "definition": "Qlib close / close 1 observed trading bar earlier - 1."},
    "ret_5": {"unit": "ratio", "definition": "Qlib close / close 5 observed trading bars earlier - 1."},
    "ret_20": {"unit": "ratio", "definition": "Qlib close / close 20 observed trading bars earlier - 1."},
    "ret_60": {"unit": "ratio", "definition": "Qlib close / close 60 observed trading bars earlier - 1."},
    "intraday": {"unit": "ratio", "definition": "Qlib close / Qlib open - 1."},
    "amplitude": {"unit": "ratio", "definition": "(Qlib high - Qlib low) / previous observed Qlib close."},
    "volatility20": {"unit": "daily-return ratio", "definition": "Sample standard deviation (ddof=1) of ret_1 over a complete 20-bar window; not annualised."},
    "downside20": {"unit": "daily-return ratio", "definition": "sqrt(mean(min(ret_1, 0)^2)) over a complete 20-bar window; not annualised."},
    "drawdown60": {"unit": "ratio", "definition": "Qlib close / rolling 60-bar maximum Qlib close - 1; requires 60 valid closes."},
    "amount_log": {"unit": "ln(CNY)", "definition": "Natural logarithm of daily turnover, only when turnover > 0."},
    "unit_nav": {"unit": "CNY per fund unit", "definition": "Most recent NAV whose publish_date is strictly before the current observed trading day."},
    "price_nav_premium": {"unit": "ratio", "definition": "raw_close / unit_nav - 1; Qlib-normalised close is never used."},
    "fund_share": {"unit": "fund units", "definition": "Most recent conservatively available fund share observation."},
    "turnover_rate": {"unit": "ratio", "definition": "raw_volume / fund_share when both are available; not the turnover amount."},
}


MINUTE_DEFINITIONS: dict[str, dict[str, str]] = {
    "minute_intraday_return": {"unit": "ratio", "definition": "Last observed close / first observed open of the same session - 1."},
    "minute_realized_volatility": {"unit": "bar-return ratio", "definition": "sqrt(sum(r_i^2)); r_0=first close/first open-1 and later r_i=close/previous observed close-1 within this session only; all bar returns must be valid."},
    "minute_downside_volatility": {"unit": "bar-return ratio", "definition": "sqrt(sum(min(r_i, 0)^2)) using the same within-session returns and completeness rule."},
    "minute_max_drawdown": {"unit": "ratio", "definition": "Minimum of observed close / running maximum observed close - 1 within the session."},
    "minute_last_bar_return": {"unit": "ratio", "definition": "Last close / previous observed close - 1; for a one-bar session, last close / first open - 1."},
    "minute_close_vwap_deviation": {"unit": "ratio", "definition": "Last close / (sum observed turnover / sum observed volume) - 1; requires positive total volume."},
    "minute_pm_am_return_difference": {"unit": "ratio", "definition": "(last close / last morning close - 1) - (last morning close / first open - 1); requires morning and afternoon bars."},
    "minute_amount_hhi": {"unit": "ratio in [0, 1]", "definition": "sum(turnover_i^2) / sum(turnover_i)^2 over observed bars."},
    "minute_amount_cv": {"unit": "ratio", "definition": "Population standard deviation of observed bar turnover / mean observed bar turnover."},
    "minute_amplitude": {"unit": "ratio", "definition": "(maximum observed high - minimum observed low) / first observed open."},
    "minute_close_location": {"unit": "ratio in [0, 1]", "definition": "(last close - minimum low) / (maximum high - minimum low); undefined for a zero range."},
    "minute_up_bar_ratio": {"unit": "ratio in [0, 1]", "definition": "Fraction of strictly positive within-session bar returns; zero is not an up bar."},
}


DAY_OUTPUT_COLUMNS = [
    "close", "raw_close", "raw_volume", "turnover",
    "ret_1", "ret_5", "ret_20", "ret_60", "intraday", "amplitude",
    "volatility20", "downside20", "drawdown60", "amount_log",
    "unit_nav", "price_nav_premium", "fund_share", "turnover_rate",
    "nav_publish_date", "share_publish_date", "nav_missing", "share_missing",
    "day_quality_missing_count", "day_quality_status",
]


MINUTE_OUTPUT_COLUMNS = [
    *MINUTE_DEFINITIONS,
    "bar_count", "expected_bar_count", "missing_bar_count", "coverage",
    "minute_return_count", "minute_quality_missing_count", "minute_quality_status",
]


def _instrument(value: Any) -> str:
    """Return one canonical identity without conflating .OF with a listed ETF."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    text = str(value).strip().upper()
    if not text:
        return ""
    text = text.replace(":", ".")
    match = re.fullmatch(r"([A-Z0-9]+)\.(SH|SZ|BJ|XSHG|XSHE|BJSE|OF)", text)
    if match:
        code, market = match.groups()
        market = {"XSHG": "SH", "XSHE": "SZ", "BJSE": "BJ"}.get(market, market)
        return market + code
    return text


def _identity(frame: pd.DataFrame) -> pd.Series:
    result = pd.Series("", index=frame.index, dtype="object")
    for column in ("instrument", "etf_code", "symbol", "trade_code"):
        if column in frame.columns:
            candidate = frame[column].map(_instrument)
            result = result.mask(result.eq(""), candidate)
    return result


def _local_timestamp(value: Any) -> pd.Timestamp:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return pd.NaT
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return pd.NaT
    if isinstance(value, (int, float, np.integer, np.floating)):
        text = str(int(value))
    else:
        text = str(value).strip()
    if not text:
        return pd.NaT
    try:
        if re.fullmatch(r"\d{8}", text):
            return pd.to_datetime(text, format="%Y%m%d")
        timestamp = pd.Timestamp(text)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(SESSION_TIME_ZONE).tz_localize(None)
    return timestamp


def _local_datetime_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.map(_local_timestamp), errors="coerce")


def _millis_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    timestamp = pd.to_datetime(numeric, unit="ms", errors="coerce", utc=True)
    return timestamp.dt.tz_convert(SESSION_TIME_ZONE).dt.tz_localize(None)


def _numeric(series: pd.Series) -> pd.Series:
    result = pd.to_numeric(series, errors="coerce")
    return result.where(np.isfinite(result))


def _invalid_numeric_count(frame: pd.DataFrame, columns: list[str]) -> int:
    count = 0
    for column in columns:
        if column not in frame.columns:
            continue
        original = frame[column]
        converted = _numeric(original)
        count += int((original.notna() & converted.isna()).sum())
    return count


def _empty(columns: list[str]) -> pd.DataFrame:
    index = pd.MultiIndex.from_arrays([[], []], names=INDEX_NAMES)
    return pd.DataFrame(index=index, columns=columns)


def _prepare_daily(key: Any, value: pd.DataFrame) -> tuple[pd.DataFrame, str, dict[str, int]]:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"daily[{key!r}] must be a pandas DataFrame")
    frame = value.copy()
    if isinstance(frame.index, pd.MultiIndex) and {"instrument", "datetime"}.issubset(frame.index.names):
        frame = frame.reset_index()
    identities = sorted(set(_identity(frame)) - {""})
    if len(identities) > 1:
        raise ValueError(f"Mixed instruments in daily[{key!r}]: {identities}")
    key_identity = _instrument(key)
    instrument = identities[0] if identities else key_identity
    if identities and key_identity and key_identity != instrument:
        raise ValueError(f"Daily key {key!r} does not match its symbol {instrument!r}")
    if not instrument:
        raise ValueError(f"daily[{key!r}] has no instrument identity")
    date_column = next((c for c in ("date", "datetime", "trade_date") if c in frame.columns), None)
    if date_column is None:
        raise ValueError(f"daily[{key!r}] needs a date/datetime/trade_date column")
    frame["_day"] = _local_datetime_series(frame[date_column]).dt.normalize()
    if frame["_day"].isna().any():
        raise ValueError(f"daily[{key!r}] contains an invalid timestamp")
    frame["_source_order"] = np.arange(len(frame))
    frame = frame.sort_values(["_day", "_source_order"])
    duplicates = int(frame.duplicated("_day", keep="last").sum())
    frame = frame.drop_duplicates("_day", keep="last").set_index("_day").sort_index()

    numeric_columns = [
        "open", "high", "low", "close", "raw_open", "raw_high", "raw_low",
        "raw_close", "raw_volume", "turnover", "money", "volume", "factor", "vwap",
    ]
    invalid = _invalid_numeric_count(frame, numeric_columns)
    for column in numeric_columns:
        frame[column] = _numeric(frame[column]) if column in frame.columns else np.nan
    if "money" in frame.columns:
        frame["turnover"] = frame["turnover"].fillna(frame["money"])
    # Reconstructing Qlib OHLC uses the explicit raw*factor identity.  The raw
    # fields are never reconstructed in the opposite direction for NAV use.
    for field in ("open", "high", "low", "close"):
        raw = frame["raw_" + field]
        if "factor" in frame.columns:
            frame[field] = frame[field].fillna(raw * frame["factor"])
    return frame, instrument, {"input_rows": len(value), "duplicates_removed": duplicates, "invalid_numeric_cells": invalid}


def _prepare_nav_share(nav_share: pd.DataFrame | None, instruments: set[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    if nav_share is None:
        frame = pd.DataFrame()
    elif isinstance(nav_share, pd.DataFrame):
        frame = nav_share.copy()
    else:
        raise TypeError("nav_share must be a pandas DataFrame or None")
    quality: dict[str, Any] = {
        "provided": nav_share is not None,
        "input_rows": len(frame),
        "nav_publish_date_required": True,
        "share_publish_date_required": True,
        "trade_date_is_not_disclosure_proof": True,
        "unmatched_identity_rows": 0,
        "nav_missing_publish_date_rows": 0,
        "share_missing_publish_date_rows": 0,
        "nav_invalid_value_rows": 0,
        "share_invalid_value_rows": 0,
    }
    if frame.empty:
        for column in ("_identity", "_publish_ts", "_publish_day", "_record_day", "unit_nav", "fund_share", "_source_order"):
            frame[column] = pd.Series(dtype="object")
        return frame, quality
    if isinstance(frame.index, pd.MultiIndex) and {"instrument", "datetime"}.issubset(frame.index.names):
        frame = frame.reset_index()
    frame["_identity"] = _identity(frame)
    quality["unmatched_identity_rows"] = int((~frame["_identity"].isin(instruments)).sum())
    frame["_publish_ts"] = (
        _local_datetime_series(frame["publish_date"])
        if "publish_date" in frame.columns else pd.Series(pd.NaT, index=frame.index)
    )
    frame["_publish_day"] = frame["_publish_ts"].dt.normalize()
    record_day = pd.Series(pd.NaT, index=frame.index)
    for record_column in ("nav_date", "trade_date", "date"):
        if record_column in frame.columns:
            candidate = _local_datetime_series(frame[record_column]).dt.normalize()
            record_day = record_day.fillna(candidate)
    frame["_record_day"] = record_day
    share_column = next((c for c in ("fund_share", "total_share", "share", "end_share") if c in frame.columns), None)
    frame["unit_nav"] = _numeric(frame["unit_nav"]) if "unit_nav" in frame.columns else np.nan
    frame["fund_share"] = _numeric(frame[share_column]) if share_column else np.nan
    frame["_source_order"] = np.arange(len(frame))
    quality["nav_missing_publish_date_rows"] = int((frame["unit_nav"].notna() & frame["_publish_day"].isna()).sum())
    quality["share_missing_publish_date_rows"] = int((frame["fund_share"].notna() & frame["_publish_day"].isna()).sum())
    quality["nav_invalid_value_rows"] = int((frame["unit_nav"].notna() & (frame["unit_nav"] <= 0)).sum())
    quality["share_invalid_value_rows"] = int((frame["fund_share"].notna() & (frame["fund_share"] <= 0)).sum())
    return frame, quality


def _pit_series(
    days: pd.DatetimeIndex,
    records: pd.DataFrame,
    instrument: str,
    field: str,
) -> tuple[pd.Series, pd.Series]:
    """Use the first observed instrument bar strictly after disclosure day.

    Date-only values do not establish that a release was visible before a daily
    signal was computed.  Even a timestamped publication is therefore delayed to
    the next observed trading bar; no attempt is made to infer a pre-close time.
    """
    values = pd.Series(np.nan, index=days, dtype="float64")
    published = pd.Series(pd.NaT, index=days, dtype="datetime64[ns]")
    if records.empty:
        return values, published
    valid = records["_identity"].eq(instrument) & records["_publish_day"].notna()
    valid &= records[field].notna() & np.isfinite(records[field]) & (records[field] > 0)
    candidates = records.loc[valid].copy()
    if candidates.empty:
        return values, published
    locations = days.searchsorted(candidates["_publish_day"], side="right")
    candidates = candidates.loc[np.asarray(locations) < len(days)].copy()
    if candidates.empty:
        return values, published
    locations = days.searchsorted(candidates["_publish_day"], side="right")
    candidates["_available_day"] = days[np.asarray(locations)]
    candidates = candidates.sort_values(
        ["_available_day", "_publish_ts", "_record_day", "_source_order"],
        na_position="first",
    )
    selected = candidates.drop_duplicates("_available_day", keep="last")
    values.loc[selected["_available_day"]] = selected[field].to_numpy(dtype="float64")
    published.loc[selected["_available_day"]] = selected["_publish_ts"].to_numpy()
    return values.ffill(), published.ffill()


def build_day_features(
    daily: dict[str, pd.DataFrame],
    nav_share: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build PIT-aware daily ETF features keyed by instrument and datetime."""
    if not isinstance(daily, dict):
        raise TypeError("daily must be a dictionary of instrument DataFrames")
    prepared: list[tuple[pd.DataFrame, str, dict[str, int]]] = [
        _prepare_daily(key, value) for key, value in daily.items()
    ]
    nav_records, nav_quality = _prepare_nav_share(nav_share, {item[1] for item in prepared})
    outputs: list[pd.DataFrame] = []
    duplicate_count = 0
    invalid_count = 0
    input_rows = 0
    for frame, instrument, quality in prepared:
        duplicate_count += quality["duplicates_removed"]
        invalid_count += quality["invalid_numeric_cells"]
        input_rows += quality["input_rows"]
        if frame.empty:
            continue
        close = frame["close"].where(frame["close"] > 0)
        opened = frame["open"].where(frame["open"] > 0)
        high = frame["high"].where(frame["high"] > 0)
        low = frame["low"].where(frame["low"] > 0)
        turnover = frame["turnover"].where(frame["turnover"] >= 0)
        out = frame[["close", "raw_close", "raw_volume", "turnover"]].copy()
        out["close"] = close
        for period in (1, 5, 20, 60):
            out[f"ret_{period}"] = close / close.shift(period) - 1
        out["intraday"] = close / opened - 1
        valid_range = high.notna() & low.notna() & (high >= low)
        out["amplitude"] = ((high - low) / close.shift(1)).where(valid_range)
        out["volatility20"] = out["ret_1"].rolling(20, min_periods=20).std(ddof=1)
        out["downside20"] = np.sqrt(
            out["ret_1"].clip(upper=0).pow(2).rolling(20, min_periods=20).mean()
        )
        out["drawdown60"] = close / close.rolling(60, min_periods=60).max() - 1
        out["amount_log"] = np.log(turnover.where(turnover > 0))
        out["unit_nav"], out["nav_publish_date"] = _pit_series(frame.index, nav_records, instrument, "unit_nav")
        out["fund_share"], out["share_publish_date"] = _pit_series(frame.index, nav_records, instrument, "fund_share")
        raw_close = frame["raw_close"].where(frame["raw_close"] > 0)
        out["price_nav_premium"] = raw_close / out["unit_nav"].where(out["unit_nav"] > 0) - 1
        raw_volume = frame["raw_volume"].where(frame["raw_volume"] >= 0)
        out["turnover_rate"] = raw_volume / out["fund_share"].where(out["fund_share"] > 0)
        out["nav_missing"] = out["unit_nav"].isna()
        out["share_missing"] = out["fund_share"].isna()
        core = out[["ret_1", "intraday", "amplitude", "amount_log"]]
        out["day_quality_missing_count"] = core.isna().sum(axis=1).astype("int64")
        out["day_quality_status"] = np.where(out["day_quality_missing_count"].eq(0), "core_complete", "core_incomplete")
        numeric_features = list(DAY_DEFINITIONS)
        out[numeric_features] = out[numeric_features].replace([np.inf, -np.inf], np.nan)
        out = out.reindex(columns=DAY_OUTPUT_COLUMNS)
        out.index = pd.MultiIndex.from_arrays(
            [np.repeat(instrument, len(out)), out.index], names=INDEX_NAMES
        )
        outputs.append(out)
    if not outputs:
        result = _empty(DAY_OUTPUT_COLUMNS)
    else:
        result = pd.concat(outputs).sort_index()
    result.attrs = {
        "schema_version": SCHEMA_VERSION,
        "time_zone": SESSION_TIME_ZONE,
        "datetime_convention": "Naive Asia/Shanghai trading-day midnight.",
        "feature_definitions": DAY_DEFINITIONS,
        "quality": {
            "input_rows": input_rows,
            "output_rows": len(result),
            "duplicate_timestamps_removed_keep_last": duplicate_count,
            "invalid_numeric_cells_become_nan": invalid_count,
            "no_missing_prices_or_amounts_replaced_with_zero": True,
            "nav_share": nav_quality,
        },
        "nav_pit_policy": {
            "availability": "First observed instrument trading bar strictly after publish_date.",
            "date_only_limitation": "A YYYYMMDD/date-only publish_date has no disclosed time and cannot prove pre-close availability; it is conservatively delayed by one observed trading bar.",
            "timestamp_limitation": "Timestamped publications are delayed too because no signal-cutoff timestamp is supplied.",
            "missing_publish_date": "The NAV/share value is unused, never inferred from nav_date/trade_date and never filled with zero.",
            "share_limitation": "fund_share uses the same strict disclosure rule. A period/trade date alone is not a real disclosed timestamp; without publish_date the share remains unavailable.",
            "premium": "raw_close/unit_nav-1 only. Qlib close is normalised and is forbidden in this ratio.",
            "no_cross_sectional_aggregation": "Shares, turnover and money flows are never summed across instruments or feature modes.",
        },
        "l2_or_order_book_fields_used": False,
    }
    return result


def _prepare_minutes(minutes: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    if not isinstance(minutes, pd.DataFrame):
        raise TypeError("minutes must be a pandas DataFrame")
    frame = minutes.copy()
    if isinstance(frame.index, pd.MultiIndex) and {"instrument", "datetime"}.issubset(frame.index.names):
        frame = frame.reset_index()
    quality = {"input_rows": len(frame), "duplicates_removed": 0, "invalid_numeric_cells": 0}
    if frame.empty:
        return frame, quality
    frame["_identity"] = _identity(frame)
    if frame["_identity"].eq("").any():
        raise ValueError("Every minute bar needs a symbol/instrument identity")
    timestamp: pd.Series | None = None
    if "ts_millis" in frame.columns:
        timestamp = _millis_series(frame["ts_millis"])
    for column in ("timestamp", "datetime", "trade_time", "ts_millis_open", "time"):
        if column not in frame.columns:
            continue
        candidate = _millis_series(frame[column]) if column == "ts_millis_open" else _local_datetime_series(frame[column])
        timestamp = candidate if timestamp is None else timestamp.fillna(candidate)
    if timestamp is None:
        raise ValueError("Minute bars need ts_millis or a timestamp/datetime/trade_time column")
    frame["_timestamp"] = timestamp
    if frame["_timestamp"].isna().any():
        raise ValueError("Minute bars contain invalid timestamps")
    frame["_day"] = frame["_timestamp"].dt.normalize()
    frame["_source_order"] = np.arange(len(frame))
    frame = frame.sort_values(["_identity", "_timestamp", "_source_order"])
    quality["duplicates_removed"] = int(frame.duplicated(["_identity", "_timestamp"], keep="last").sum())
    frame = frame.drop_duplicates(["_identity", "_timestamp"], keep="last")
    numeric_columns = ["open", "high", "low", "close", "volume", "turnover", "money", "amount"]
    quality["invalid_numeric_cells"] = _invalid_numeric_count(frame, numeric_columns)
    for column in numeric_columns:
        frame[column] = _numeric(frame[column]) if column in frame.columns else np.nan
    amount_column = next((c for c in ("turnover", "money", "amount") if c in frame.columns), None)
    frame["_amount"] = frame[amount_column] if amount_column else np.nan
    return frame, quality


def _minute_row(frame: pd.DataFrame) -> dict[str, Any]:
    opened = frame["open"].where(frame["open"] > 0).reset_index(drop=True)
    high = frame["high"].where(frame["high"] > 0).reset_index(drop=True)
    low = frame["low"].where(frame["low"] > 0).reset_index(drop=True)
    close = frame["close"].where(frame["close"] > 0).reset_index(drop=True)
    volume = frame["volume"].where(frame["volume"] >= 0).reset_index(drop=True)
    amount = frame["_amount"].where(frame["_amount"] >= 0).reset_index(drop=True)
    timestamps = frame["_timestamp"].reset_index(drop=True)
    bar_count = len(frame)
    result: dict[str, Any] = {column: np.nan for column in MINUTE_DEFINITIONS}
    if not bar_count:
        return result
    first_open = opened.iloc[0]
    last_close = close.iloc[-1]
    result["minute_intraday_return"] = last_close / first_open - 1
    returns = close / close.shift(1) - 1
    if bar_count:
        returns.iloc[0] = close.iloc[0] / opened.iloc[0] - 1
    returns = returns.replace([np.inf, -np.inf], np.nan)
    return_count = int(returns.notna().sum())
    if return_count == bar_count:
        result["minute_realized_volatility"] = float(np.sqrt(returns.pow(2).sum()))
        result["minute_downside_volatility"] = float(np.sqrt(returns.clip(upper=0).pow(2).sum()))
        result["minute_up_bar_ratio"] = float((returns > 0).mean())
    if close.notna().all():
        result["minute_max_drawdown"] = float((close / close.cummax() - 1).min())
    if bar_count >= 2:
        result["minute_last_bar_return"] = close.iloc[-1] / close.iloc[-2] - 1
    else:
        result["minute_last_bar_return"] = close.iloc[-1] / opened.iloc[0] - 1
    amounts_complete = amount.notna().all()
    volumes_complete = volume.notna().all()
    total_amount = float(amount.sum()) if amounts_complete else np.nan
    total_volume = float(volume.sum()) if volumes_complete else np.nan
    if amounts_complete and volumes_complete and total_volume > 0:
        session_vwap = total_amount / total_volume
        result["minute_close_vwap_deviation"] = last_close / session_vwap - 1
    if amounts_complete and total_amount > 0:
        result["minute_amount_hhi"] = float(amount.pow(2).sum() / total_amount**2)
        mean_amount = total_amount / bar_count
        result["minute_amount_cv"] = float(np.sqrt(((amount - mean_amount) ** 2).mean()) / mean_amount)
    session_range_valid = high.notna().all() and low.notna().all() and bool((high >= low).all())
    if session_range_valid:
        highest = float(high.max())
        lowest = float(low.min())
        result["minute_amplitude"] = (highest - lowest) / first_open - 0.0
        if highest > lowest:
            result["minute_close_location"] = (last_close - lowest) / (highest - lowest)
    morning = timestamps.dt.hour < 12
    if morning.any() and (~morning).any():
        morning_close = close.loc[morning].iloc[-1]
        morning_return = morning_close / first_open - 1
        afternoon_return = last_close / morning_close - 1
        result["minute_pm_am_return_difference"] = afternoon_return - morning_return
    result.update({
        "bar_count": bar_count,
        "expected_bar_count": EXPECTED_60_MINUTE_BARS,
        "missing_bar_count": max(EXPECTED_60_MINUTE_BARS - bar_count, 0),
        "coverage": bar_count / EXPECTED_60_MINUTE_BARS,
        "minute_return_count": return_count,
    })
    core_missing = sum(pd.isna(result[column]) for column in (
        "minute_intraday_return", "minute_realized_volatility",
        "minute_downside_volatility", "minute_max_drawdown",
        "minute_close_vwap_deviation", "minute_amount_hhi", "minute_amount_cv",
    ))
    result["minute_quality_missing_count"] = int(core_missing + (bar_count != EXPECTED_60_MINUTE_BARS))
    result["minute_quality_status"] = "complete" if result["minute_quality_missing_count"] == 0 else "incomplete"
    return result


def build_minute_features(minutes: pd.DataFrame) -> pd.DataFrame:
    """Aggregate observed 60-minute bars without inventing missing bars or L2."""
    frame, quality = _prepare_minutes(minutes)
    records: list[dict[str, Any]] = []
    if not frame.empty:
        for (instrument, day), group in frame.groupby(["_identity", "_day"], sort=True):
            row = _minute_row(group)
            row.update({"instrument": instrument, "datetime": day})
            records.append(row)
    if records:
        result = pd.DataFrame(records).set_index(INDEX_NAMES).sort_index()
        result = result.reindex(columns=MINUTE_OUTPUT_COLUMNS)
    else:
        result = _empty(MINUTE_OUTPUT_COLUMNS)
    result.attrs = {
        "schema_version": SCHEMA_VERSION,
        "time_zone": SESSION_TIME_ZONE,
        "datetime_convention": "ts_millis is converted from UTC to Asia/Shanghai before assigning the observed trading day.",
        "feature_definitions": MINUTE_DEFINITIONS,
        "coverage_policy": {
            "source_interval_minutes": 60,
            "expected_bar_count": EXPECTED_60_MINUTE_BARS,
            "expected_session": "Four hourly A-share ETF bars; coverage=observed unique bars/4 and is not clipped.",
            "bar_count": "Observed unique timestamps after exact-timestamp deduplication; no forward fill, zero fill, or padding to four bars.",
            "first_bar_return": "first close/first open-1; it never uses a previous session close.",
            "gap_limitation": "Returns between observed bars can span an unobserved interval; coverage and quality flag the gap instead of inventing bars.",
        },
        "quality": {
            **quality,
            "output_sessions": len(result),
            "partial_or_excess_coverage_sessions": int((result.get("bar_count", pd.Series(dtype="float64")) != EXPECTED_60_MINUTE_BARS).sum()),
            "no_missing_numeric_values_replaced_with_zero": True,
        },
        "l2_or_order_book_fields_used": False,
    }
    return result


def _label_quality(labels: pd.Series, horizon: int) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for instrument, positions in labels.groupby(level="instrument", sort=False).indices.items():
        values = labels.iloc[positions]
        tail_size = min(horizon, len(values))
        tail = values.iloc[len(values) - tail_size:] if tail_size else values.iloc[:0]
        non_tail = values.iloc[:max(len(values) - horizon, 0)]
        tail_all_nan = bool(tail.isna().all())
        has_history = len(values) > horizon
        has_nonempty_label = bool(values.notna().any())
        checks[str(instrument)] = {
            "rows": len(values),
            "horizon": horizon,
            "tail_rows_checked": tail_size,
            "tail_all_nan": tail_all_nan,
            "non_null_labels": int(values.notna().sum()),
            "has_more_than_horizon_rows": has_history,
            "valid": bool(tail_all_nan and has_history and has_nonempty_label),
        }
    return {
        "per_instrument": checks,
        "verified_nonempty": bool(checks) and all(item["valid"] for item in checks.values()),
        "empty_result_is_not_a_pass": True,
    }


def _future_return_labels(day_features: pd.DataFrame, horizon: int) -> pd.Series:
    label = pd.Series(np.nan, index=day_features.index, name=f"return_{horizon}", dtype="float64")
    if "close" not in day_features.columns:
        return label
    for _, positions in day_features.groupby(level="instrument", sort=False).indices.items():
        close = pd.to_numeric(day_features["close"].iloc[positions], errors="coerce")
        close = close.where(np.isfinite(close) & (close > 0))
        values = close.shift(-horizon) / close - 1
        label.iloc[positions] = values.replace([np.inf, -np.inf], np.nan).to_numpy()
    return label


def _external_labels(labels: Any, index: pd.MultiIndex, horizon: int) -> pd.Series:
    name = f"return_{horizon}"
    if isinstance(labels, pd.DataFrame):
        if name in labels.columns:
            series = labels[name]
        elif "label" in labels.columns:
            series = labels["label"]
        elif len(labels.columns) == 1:
            series = labels.iloc[:, 0]
        else:
            raise ValueError(f"labels DataFrame needs {name!r}, 'label', or exactly one column")
    elif isinstance(labels, pd.Series):
        series = labels
    else:
        raise TypeError("labels must be a pandas Series/DataFrame or None")
    if not isinstance(series.index, pd.MultiIndex):
        raise ValueError("labels must use a MultiIndex(instrument, datetime)")
    return pd.to_numeric(series, errors="coerce").reindex(index).rename(name)


def build_feature_panel(
    day_features: pd.DataFrame,
    minute_features: pd.DataFrame,
    horizon: int = 5,
    labels: pd.DataFrame | pd.Series | None = None,
) -> pd.DataFrame:
    """Outer-align day/minute features; optional labels keep the future tail empty."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(day_features, pd.DataFrame) or not isinstance(minute_features, pd.DataFrame):
        raise TypeError("day_features and minute_features must be DataFrames")
    for frame, name in ((day_features, "day_features"), (minute_features, "minute_features")):
        if not isinstance(frame.index, pd.MultiIndex) or list(frame.index.names) != INDEX_NAMES:
            raise ValueError(f"{name} must have MultiIndex{INDEX_NAMES}")
        if frame.index.has_duplicates:
            raise ValueError(f"{name} contains duplicate instrument/datetime rows")
    day = day_features.sort_index()
    minute = minute_features.sort_index()
    all_index = day.index.union(minute.index).sort_values()
    panel = day.reindex(all_index).join(minute.reindex(all_index), how="left")
    day_present = all_index.isin(day.index)
    minute_present = all_index.isin(minute.index)
    panel["day_present"] = day_present
    panel["minute_present"] = minute_present
    panel["day_only"] = day_present & ~minute_present
    panel["minute_only"] = ~day_present & minute_present
    panel["day_minute"] = day_present & minute_present
    panel["feature_coverage"] = np.select(
        [panel["day_minute"], panel["day_only"], panel["minute_only"]],
        ["day_minute", "day_only", "minute_only"],
        default="missing",
    )

    day_count = (
        pd.to_numeric(panel["day_quality_missing_count"], errors="coerce")
        if "day_quality_missing_count" in panel.columns
        else pd.Series(np.nan, index=panel.index)
    )
    minute_count = (
        pd.to_numeric(panel["minute_quality_missing_count"], errors="coerce")
        if "minute_quality_missing_count" in panel.columns
        else pd.Series(np.nan, index=panel.index)
    )
    # An absent source or an unknown quality report is one quality issue.  This
    # is a quality counter, not a replacement for any missing numeric feature.
    day_issues = day_count.fillna(1).astype("int64")
    minute_issues = minute_count.fillna(1).astype("int64")
    panel["day_missing"] = ~day_present | day_issues.gt(0)
    panel["minute_missing"] = ~minute_present | minute_issues.gt(0)
    panel["quality_missing_count"] = day_issues + minute_issues
    panel["quality_missing"] = panel["day_missing"] | panel["minute_missing"]
    panel["quality_status"] = np.where(
        day_present & minute_present & day_issues.eq(0) & minute_issues.eq(0),
        "complete", "incomplete",
    )

    if labels is None:
        forward = _future_return_labels(day, horizon)
    else:
        forward = _external_labels(labels, day.index, horizon)
        # Even externally supplied labels may not bypass the no-future tail.
        for _, positions in day.groupby(level="instrument", sort=False).indices.items():
            if len(positions):
                forward.iloc[positions[-min(horizon, len(positions)):]] = np.nan
    panel[f"return_{horizon}"] = forward.reindex(all_index).to_numpy()
    panel[f"return_{horizon}_available"] = panel[f"return_{horizon}"].notna()
    label_quality = _label_quality(forward, horizon)
    panel = panel.sort_index()
    panel.attrs = {
        "schema_version": SCHEMA_VERSION,
        "time_zone": SESSION_TIME_ZONE,
        "day_metadata": dict(day_features.attrs),
        "minute_metadata": dict(minute_features.attrs),
        "coverage_policy": {
            "join": "Outer join on instrument/datetime; no numeric feature is imputed for an absent modality.",
            "feature_coverage_values": ["day_only", "minute_only", "day_minute"],
            "quality_counter": "An absent modality or unavailable quality metadata adds one issue; no feature NaN is replaced by zero.",
        },
        "label_policy": {
            "column": f"return_{horizon}",
            "horizon": horizon,
            "formula": "Qlib close at T+horizon observed trading bars / Qlib close at signal day T - 1, computed independently per instrument.",
            "tail": f"The final {horizon} observed day rows per instrument are NaN; missing future bars are never zero-filled.",
            "external_labels": "Optional labels are aligned to day rows and their last horizon rows are also forced to NaN.",
            "quality": label_quality,
        },
        "quality": {
            "rows": len(panel),
            "day_minute": int(panel["day_minute"].sum()),
            "day_only": int(panel["day_only"].sum()),
            "minute_only": int(panel["minute_only"].sum()),
        },
        "l2_or_order_book_fields_used": False,
    }
    return panel


__all__ = ["build_day_features", "build_minute_features", "build_feature_panel"]
