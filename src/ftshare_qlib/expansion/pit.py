"""Explicit point-in-time universe segments and safe Qlib instruments output.

The input contract is deliberately small: ``symbol,start_date,end_date,quality,
source_as_of`` with an optional numeric ``weight``. Dates on membership segments
are inclusive. This module never downloads a current constituent list and never
turns an estimated/drifted weight snapshot into proof of historical membership.

``source_as_of`` is retained as provenance. It is not silently reinterpreted as
an announcement timestamp; callers must supply the source timeline appropriate
to their research. Required values are rejected when absent: there is no
fill-forward, fill-backward, zero, NaN, or current-constituent fallback.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from . import RESEARCH_SCHEMA_VERSION
from ..normalize import normalize_symbol


REQUIRED_FIELDS = ("symbol", "start_date", "end_date", "quality", "source_as_of")
INPUT_FIELDS = frozenset((*REQUIRED_FIELDS, "weight"))
PROVEN_QUALITIES = frozenset({"anchor", "official", "verified", "actual", "observed", "historical"})
UNPROVEN_QUALITIES = frozenset({"estimated", "drift"})
STATIC_MODE = "explicit_static_not_pit"
STATIC_QUALITY = "explicit_static_not_pit"
PIT_MODE = "pit"
_INSTRUMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or non-string required field: {field}")
    return value.strip()


def _date(value: object, field: str) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = _required_text(value, field)
    try:
        if re.fullmatch(r"\d{8}", text):
            return dt.datetime.strptime(text, "%Y%m%d").date()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {field}: {value!r}") from exc
    raise ValueError(f"Invalid {field}: expected YYYYMMDD or YYYY-MM-DD, got {value!r}")


def _source_as_of(value: object) -> str:
    """Validate and canonicalize a source date or ISO-8601 source timestamp."""
    if isinstance(value, dt.datetime):
        return value.isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    text = _required_text(value, "source_as_of")
    if re.fullmatch(r"\d{8}", text) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return _date(text, "source_as_of").isoformat()
    try:
        parsed = dt.datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text)
    except ValueError as exc:
        raise ValueError(f"Invalid source_as_of: {value!r}") from exc
    return parsed.isoformat()


def _weight(value: object) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError("Invalid boolean weight")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric weight: {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"Weight must be finite and non-negative: {value!r}")
    return parsed


def _normalize_membership_symbol(value: object) -> str:
    text = _required_text(value, "symbol").upper()
    if re.fullmatch(r"(?:SH|SZ)\d{6}", text):
        return text
    return normalize_symbol(text)


def _mode(value: str) -> str:
    if value not in {PIT_MODE, STATIC_MODE}:
        raise ValueError(f"mode must be 'pit' or '{STATIC_MODE}'; static mode must be explicit")
    return value


def validate_universe_records(records: Iterable[Mapping[str, object]]) -> list[dict]:
    """Return canonical records; reject bad symbols, dates, sources and overlaps.

    Segment end dates are inclusive, so two segments for the same symbol overlap
    when the later one starts on or before the earlier one's end date. Re-entry
    after at least one absent calendar day is legal and is not treated as a gap
    in the source merely because one symbol left the universe.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of row mappings")
    rows = list(records)
    if not rows:
        raise ValueError("Universe records are required")
    canonical = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("Every universe record must be a mapping")
        missing = sorted(set(REQUIRED_FIELDS) - set(row))
        extra = sorted(set(row) - INPUT_FIELDS)
        if missing or extra:
            raise ValueError(f"Universe record schema mismatch; missing={missing}, unexpected={extra}")
        symbol = _normalize_membership_symbol(row["symbol"])
        start = _date(row["start_date"], "start_date")
        end = _date(row["end_date"], "end_date")
        if start > end:
            raise ValueError(f"Empty membership segment for {symbol}: {start} > {end}")
        quality = _required_text(row["quality"], "quality").lower()
        canonical.append(
            {
                "symbol": symbol,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "quality": quality,
                "source_as_of": _source_as_of(row["source_as_of"]),
                "weight": _weight(row.get("weight")),
            }
        )
    canonical.sort(key=lambda row: (row["symbol"], row["start_date"], row["end_date"], row["source_as_of"]))
    for previous, current in zip(canonical, canonical[1:]):
        if previous["symbol"] == current["symbol"] and current["start_date"] <= previous["end_date"]:
            raise ValueError(
                f"Duplicate or overlapping inclusive segments for {current['symbol']}: "
                f"{previous['start_date']}..{previous['end_date']} and "
                f"{current['start_date']}..{current['end_date']}"
            )
    return canonical


def load_universe_csv(path: str | Path) -> list[dict]:
    """Read the explicit UTF-8 CSV schema, with optional ``weight``.

    Header order is flexible, but missing, duplicate and unexpected columns are
    errors. Blank physical rows are ignored; partially blank records are not.
    """
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if fields is None:
            raise ValueError("Universe CSV has no header")
        if len(fields) != len(set(fields)):
            raise ValueError("Universe CSV has duplicate columns")
        missing = sorted(set(REQUIRED_FIELDS) - set(fields))
        extra = sorted(set(fields) - INPUT_FIELDS)
        if missing or extra:
            raise ValueError(f"Universe CSV schema mismatch; missing={missing}, unexpected={extra}")
        rows = []
        for row in reader:
            if None in row:
                raise ValueError(f"Universe CSV line {reader.line_num} has extra cells")
            if all(value is None or not str(value).strip() for value in row.values()):
                continue
            rows.append(row)
    return validate_universe_records(rows)


def read_universe_csv(path: str | Path) -> list[dict]:
    """Alias for callers that prefer read terminology."""
    return load_universe_csv(path)


def make_static_universe_records(
    symbols: Iterable[str],
    start_date: object,
    end_date: object,
    source_as_of: object,
    weight: object = None,
) -> list[dict]:
    """Build explicit full-window static segments, never historical/PIT proof."""
    if isinstance(symbols, str):
        raise TypeError("symbols must be an iterable, not one string")
    raw_symbols = list(symbols)
    if not raw_symbols:
        raise ValueError("Static universe requires at least one symbol")
    normalized = [_normalize_membership_symbol(symbol) for symbol in raw_symbols]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate symbol in static universe")
    return validate_universe_records(
        [
            {
                "symbol": symbol,
                "start_date": start_date,
                "end_date": end_date,
                "quality": STATIC_QUALITY,
                "source_as_of": source_as_of,
                "weight": weight,
            }
            for symbol in normalized
        ]
    )


def _require_proven_quality(records: list[dict]) -> None:
    bad = sorted({row["quality"] for row in records if row["quality"] not in PROVEN_QUALITIES})
    if bad:
        raise ValueError(
            "PIT membership quality is not proven: "
            f"{bad}; estimated/drift/current/unknown values cannot be promoted. "
            f"Use mode='{STATIC_MODE}' only for an intentionally static non-PIT universe."
        )


def _require_complete_window(records: list[dict], start: dt.date, end: dt.date) -> None:
    """Require at least one effective record on every calendar day, inclusive."""
    if not records:
        raise ValueError(f"Complete universe history is absent for {start}..{end}")
    cursor = start
    for row in sorted(records, key=lambda item: (item["start_date"], item["end_date"], item["symbol"])):
        row_start = dt.date.fromisoformat(row["start_date"])
        row_end = dt.date.fromisoformat(row["end_date"])
        if row_start > cursor:
            raise ValueError(f"Complete universe history has an empty segment beginning {cursor}")
        if row_end >= cursor:
            cursor = row_end + dt.timedelta(days=1)
        if cursor > end:
            return
    raise ValueError(f"Complete universe history has an empty segment beginning {cursor}")


def filter_universe(
    records: Iterable[Mapping[str, object]],
    start_date: object,
    end_date: object = None,
    require_complete_history: bool = False,
    mode: str = PIT_MODE,
) -> list[dict]:
    """Select and clip effective segments to an inclusive date or date range.

    With ``require_complete_history=True``, every selected segment must carry a
    proven quality and there must be no day without an effective member. This
    coverage gate does not invent missing members or claim an official index
    constituent count. Static mode is intentionally incompatible with that PIT
    history gate.
    """
    selected_mode = _mode(mode)
    start = _date(start_date, "start_date")
    end = start if end_date is None else _date(end_date, "end_date")
    if start > end:
        raise ValueError(f"Invalid requested window: {start} > {end}")
    if selected_mode == STATIC_MODE and require_complete_history:
        raise ValueError("An explicit static universe cannot satisfy a PIT complete-history claim")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of row mappings")
    raw_rows = list(records)
    if not raw_rows:
        if require_complete_history:
            raise ValueError("Complete universe history is absent: no records")
        return []
    canonical = validate_universe_records(raw_rows)
    selected = []
    for row in canonical:
        row_start = dt.date.fromisoformat(row["start_date"])
        row_end = dt.date.fromisoformat(row["end_date"])
        if row_end < start or row_start > end:
            continue
        clipped = dict(row)
        clipped["start_date"] = max(start, row_start).isoformat()
        clipped["end_date"] = min(end, row_end).isoformat()
        selected.append(clipped)
    selected.sort(key=lambda row: (row["start_date"], row["symbol"], row["end_date"], row["source_as_of"]))
    if require_complete_history:
        _require_proven_quality(selected)
        _require_complete_window(selected, start, end)
    return selected


def _atomic_target_write(target: Path, payload: bytes) -> None:
    """Atomically replace exactly target, without touching sibling artifacts."""
    instruments = target.parent
    if instruments.is_symlink():
        raise ValueError("provider/instruments must not be a symlink")
    instruments.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"Unsafe instruments target: {target}")
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp", dir=instruments)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def render_instruments(
    records: Iterable[Mapping[str, object]],
    provider: str | Path,
    name: str,
    require_complete_window: bool,
    *,
    start_date: object = None,
    end_date: object = None,
    mode: str = PIT_MODE,
) -> dict:
    """Write only ``provider/instruments/<name>.txt`` and return its provenance.

    Qlib receives exactly three tab-separated columns: lowercase symbol and
    inclusive YYYY-MM-DD start/end dates. Optional weights and source metadata
    are intentionally not emitted as additional Qlib columns. The SHA-256 is
    both returned separately and embedded in ``data_version``.
    """
    selected_mode = _mode(mode)
    if not isinstance(name, str) or not _INSTRUMENT_NAME.fullmatch(name):
        raise ValueError("Instrument name must be 1-64 ASCII letters, digits, '_' or '-', without paths")
    if (start_date is None) != (end_date is None):
        raise ValueError("start_date and end_date must be supplied together")
    canonical = validate_universe_records(records)
    if start_date is None:
        window_start = min(dt.date.fromisoformat(row["start_date"]) for row in canonical)
        window_end = max(dt.date.fromisoformat(row["end_date"]) for row in canonical)
    else:
        window_start = _date(start_date, "start_date")
        window_end = _date(end_date, "end_date")
        if window_start > window_end:
            raise ValueError(f"Invalid requested window: {window_start} > {window_end}")
    selected = filter_universe(
        canonical,
        window_start,
        window_end,
        require_complete_history=False,
        mode=selected_mode,
    )
    if not selected:
        raise ValueError("No effective membership records in the instruments window")
    if selected_mode == PIT_MODE:
        _require_proven_quality(selected)
    if require_complete_window:
        _require_complete_window(selected, window_start, window_end)
        if selected_mode == STATIC_MODE:
            partial = [
                row["symbol"]
                for row in selected
                if row["start_date"] != window_start.isoformat() or row["end_date"] != window_end.isoformat()
            ]
            if partial:
                raise ValueError(f"Static mode requires full-window segments for every symbol: {sorted(set(partial))}")

    lines = [
        "\t".join((row["symbol"].lower(), row["start_date"], row["end_date"]))
        for row in sorted(selected, key=lambda item: (item["symbol"], item["start_date"], item["end_date"]))
    ]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    provider_root = Path(provider).resolve()
    if provider_root.exists() and not provider_root.is_dir():
        raise ValueError("provider must be a directory")
    target = provider_root / "instruments" / f"{name}.txt"
    if target.parent != provider_root / "instruments":
        raise AssertionError("Instrument output escaped provider/instruments")
    _atomic_target_write(target, payload)
    return {
        "schema_version": RESEARCH_SCHEMA_VERSION,
        "data_version": f"sha256:{digest}",
        "sha256": digest,
        "path": str(target),
        "relative_path": f"instruments/{name}.txt",
        "name": name,
        "mode": selected_mode,
        "universe_kind": selected_mode,
        "historical_membership_proven": selected_mode == PIT_MODE,
        "rows": len(lines),
        "symbol_count": len({row["symbol"] for row in selected}),
        "start_date": window_start.isoformat(),
        "end_date": window_end.isoformat(),
        "date_range": "inclusive",
        "date_format": "YYYY-MM-DD",
        "separator": "tab",
        "symbol_case": "lower",
        "source_as_of": sorted({row["source_as_of"] for row in selected}),
        "qualities": sorted({row["quality"] for row in selected}),
        "require_complete_window": bool(require_complete_window),
        "coverage_rule": "at least one effective record per calendar day; no official constituent-count inference",
        "missing_value_policy": "reject missing required values; no fill, zero, NaN or current-list fallback; optional blank weight is not rendered",
        "write_policy": "atomically replace only provider/instruments/<name>.txt; preserve all sibling files",
    }


__all__ = [
    "INPUT_FIELDS",
    "PIT_MODE",
    "PROVEN_QUALITIES",
    "REQUIRED_FIELDS",
    "STATIC_MODE",
    "STATIC_QUALITY",
    "UNPROVEN_QUALITIES",
    "filter_universe",
    "load_universe_csv",
    "make_static_universe_records",
    "read_universe_csv",
    "render_instruments",
    "validate_universe_records",
]
