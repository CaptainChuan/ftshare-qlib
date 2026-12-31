"""Validated, independent index-weight observation snapshots.

This module deliberately separates three different kinds of evidence:

* decoded API rows, whose complete pagination and identities are validated;
* original source-file bytes, retained without pretending to decode legacy XLS;
* single-day PIT observations, not continuous historical constituent coverage.

No current constituent list is used as a fallback.  No weight rescaling or
announcement-time inference is performed.  The collector accepts an existing
SDK client so offline tests use a fake transport and never access the network.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from .pit import filter_universe, load_universe_csv, render_instruments, validate_universe_records


PIT_CSV_FIELDS = ("symbol", "start_date", "end_date", "quality", "source_as_of", "weight")
OLE_MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")
INDEX_WEIGHT_ROUTE = "api/v1/market/data/index/index_weight"
SOURCE_DOWNLOAD_ROUTE = "api/v1/market/data/index/index_weight"
_DATE_RE = re.compile(r"[0-9]{8}\Z")
_HEX_64_RE = re.compile(r"[0-9a-f]{64}\Z")
_SPEC_FIELDS = {"date", "index_code", "expected_count", "expected_source_id", "expected_ole_sha256"}
_SECRET_KEY_NAMES = {
    "api_key",
    "apikey",
    "authorization",
    "ftshare_api_key",
    "x_api_key",
    "access_token",
    "secret",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _date8(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a YYYYMMDD string")
    text = value.strip()
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        text = text.replace("-", "")
    if not _DATE_RE.fullmatch(text):
        raise ValueError(f"{field} must be YYYYMMDD or YYYY-MM-DD")
    try:
        dt.datetime.strptime(text, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date in {field}") from exc
    return text


def _iso_date(value: object, field: str = "date") -> str:
    return dt.datetime.strptime(_date8(value, field), "%Y%m%d").date().isoformat()


def map_component_symbol(component_code: object) -> str:
    """Map a bare six-digit SH/SZ stock code without guessing other markets.

    Six-prefix codes include the already verified SH main-board and STAR
    prefixes (for example 600, 688 and 689).  Zero/three prefixes are SZ.
    Bare BJ-looking codes and already-suffixed/non-string inputs are rejected.
    """
    if not isinstance(component_code, str) or not re.fullmatch(r"[0-9]{6}", component_code):
        raise ValueError("component_code must be exactly six ASCII digits")
    if component_code.startswith("6"):
        market = "SH"
    elif component_code.startswith(("0", "3")):
        market = "SZ"
    else:
        raise ValueError("Unsupported component_code market prefix; refusing to infer BJ or another market")
    return f"{component_code}.{market}"


def _normalized_secret_key(key: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")


def _assert_no_sensitive_keys(value: object) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if _normalized_secret_key(key) in _SECRET_KEY_NAMES:
                raise ValueError("Sensitive credential field found in API payload; refusing persistence")
            _assert_no_sensitive_keys(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _assert_no_sensitive_keys(child)


def _credentials(client: object) -> list[bytes]:
    """Read credentials only into memory; never return them in diagnostics."""
    candidates: list[object] = [os.environ.get("FTSHARE_API_KEY")]
    headers = getattr(client, "headers", {})
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if _normalized_secret_key(key) in _SECRET_KEY_NAMES:
                candidates.append(value)
    return [str(value).encode("utf-8") for value in candidates if value]


def _assert_bytes_have_no_credentials(payload: bytes, credentials: Iterable[bytes]) -> None:
    for credential in credentials:
        if credential and credential in payload:
            raise ValueError("Credential material detected in artifact; refusing persistence")


def _assert_no_sensitive_json(value: object, credentials: Iterable[bytes]) -> None:
    _assert_no_sensitive_keys(value)
    if isinstance(value, Mapping):
        children = value.values()
    elif isinstance(value, (list, tuple)):
        children = value
    else:
        children = [value]
    for child in children:
        if isinstance(child, (Mapping, list, tuple)):
            _assert_no_sensitive_json(child, credentials)
        elif child is not None:
            encoded = str(child).encode("utf-8")
            _assert_bytes_have_no_credentials(encoded, credentials)


def _json_bytes(value: object, credentials: Iterable[bytes]) -> bytes:
    _assert_no_sensitive_json(value, credentials)
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _atomic_write(path: Path, payload: bytes, credentials: Iterable[bytes]) -> None:
    _assert_bytes_have_no_credentials(payload, credentials)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Unsafe artifact destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError("Artifact parent must not be a symlink")
    descriptor = None
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _page_records(payload: object) -> tuple[Mapping, list]:
    if not isinstance(payload, Mapping):
        raise ValueError("Every raw API page must be a mapping")
    data = payload.get("data")
    if isinstance(data, Mapping):
        records = data.get("records", data.get("items", data.get("index_weights")))
        if isinstance(records, list):
            return data, records
    if isinstance(payload.get("items"), list):
        return payload, payload["items"]
    raise ValueError("Raw API page is missing its records/items list")


def _pagination_integer(value: object, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid pagination field: {field}")
    try:
        parsed = int(value)
        if float(value) != parsed:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid pagination field: {field}") from exc
    return parsed


def _pagination(payload: Mapping, container: Mapping) -> dict[str, int]:
    candidates: list[Mapping] = [container, payload]
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        candidates.append(metadata)
        if isinstance(metadata.get("pagination"), Mapping):
            candidates.append(metadata["pagination"])
    aliases = {
        "page": ("page", "pageNum"),
        "page_size": ("page_size", "pageSize"),
        "total": ("total", "total_items"),
        "pages": ("pages", "total_pages", "totalPages"),
    }
    result: dict[str, int] = {}
    for field, names in aliases.items():
        found: list[int] = []
        for candidate in candidates:
            for name in names:
                if candidate.get(name) is not None:
                    found.append(_pagination_integer(candidate[name], field))
        if field == "pages" and not found:
            # The live endpoint may expose index_weights/page/page_size/total
            # but omit pages. Derive it only after complete total verification.
            continue
        if not found or any(value != found[0] for value in found):
            raise ValueError(f"Missing or conflicting pagination field: {field}")
        result[field] = found[0]
    if result["page"] < 1 or result["page_size"] < 1 or result.get("pages", 1) < 1 or result["total"] < 0:
        raise ValueError("Pagination values are outside their valid ranges")
    expected_pages = math.ceil(result["total"] / result["page_size"]) if result["total"] else 1
    if "pages" not in result:
        result["pages"] = expected_pages
    if result["page"] > result["pages"]:
        raise ValueError("Current page exceeds derived page count")
    if result["pages"] != expected_pages:
        raise ValueError("Reported page count is inconsistent with total/page_size")
    return result


def _weight(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean index weights are not valid")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Index weight must be numeric") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError("Index weight must be finite and non-negative")
    return parsed


def validate_snapshot_pages(
    raw_pages: object,
    *,
    index_code: object,
    snapshot_date: object,
    expected_count: int,
    expected_source_id: str | None = None,
) -> list[dict]:
    """Return validated component rows for exactly one downloaded API snapshot."""
    if not isinstance(index_code, str) or not re.fullmatch(r"[0-9]{6}", index_code):
        raise ValueError("index_code must be a six-digit string")
    date = _date8(snapshot_date, "snapshot_date")
    if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 1:
        raise ValueError("expected_count must be a positive integer")
    if expected_source_id is not None and not _HEX_64_RE.fullmatch(expected_source_id):
        raise ValueError("expected_source_id must be a lowercase SHA-256-sized identifier")
    if not isinstance(raw_pages, (list, tuple)) or not raw_pages:
        raise ValueError("raw_pages must be a non-empty list returned by the all-pages SDK call")
    rows: list[dict] = []
    source_ids: set[str] = set()
    seen_codes: set[str] = set()
    totals: set[int] = set()
    for page_number, payload in enumerate(raw_pages, start=1):
        _assert_no_sensitive_keys(payload)
        container, records = _page_records(payload)
        pagination = _pagination(payload, container)
        totals.add(pagination["total"])
        if pagination["total"] != expected_count:
            raise ValueError(f"API total mismatch: expected {expected_count}, got {pagination['total']}")
        if pagination["page"] != page_number or pagination["pages"] != len(raw_pages):
            raise ValueError("Pagination sequence/page count is incomplete or out of order")
        remaining = pagination["total"] - (page_number - 1) * pagination["page_size"]
        expected_page_rows = min(pagination["page_size"], remaining)
        if len(records) != expected_page_rows:
            raise ValueError(f"Page {page_number} row count does not match complete pagination")
        for row in records:
            if not isinstance(row, Mapping):
                raise ValueError("Every component row must be a mapping")
            for field in ("component_code", "component_name", "date", "index_code", "url_hash", "weight"):
                if field not in row:
                    raise ValueError(f"Missing required component field: {field}")
            code = row["component_code"]
            symbol = map_component_symbol(code)
            if code in seen_codes:
                raise ValueError(f"Duplicate component_code across snapshot pages: {code}")
            seen_codes.add(code)
            if row["index_code"] != index_code:
                raise ValueError(f"index_code identity mismatch for component {code}")
            if _date8(row["date"], "component date") != date:
                raise ValueError(f"Snapshot date identity mismatch for component {code}")
            source_id = row["url_hash"]
            if not isinstance(source_id, str) or not _HEX_64_RE.fullmatch(source_id):
                raise ValueError(f"Invalid source url_hash for component {code}")
            if expected_source_id is not None and source_id != expected_source_id:
                raise ValueError("Snapshot source url_hash does not match its independently verified source id")
            source_ids.add(source_id)
            if not isinstance(row["component_name"], str) or not row["component_name"].strip():
                raise ValueError(f"Missing component_name for {code}")
            weight = _weight(row["weight"])
            normalized = dict(row)
            # Float conversion validates and round-trips the numeric value.  It
            # does not rescale, normalize, or reinterpret the weight's meaning.
            normalized["weight"] = weight
            normalized["symbol"] = symbol
            rows.append(normalized)
    if totals != {expected_count} or len(rows) != expected_count:
        raise ValueError("Combined API row count does not match the declared snapshot total")
    if len(source_ids) != 1:
        raise ValueError("One snapshot must have exactly one shared source url_hash")
    rows.sort(key=lambda row: row["component_code"])
    return rows


def _utc_timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def to_pit_records(rows: Iterable[Mapping], retrieved_at: str) -> list[dict]:
    """Convert validated rows to inclusive single-day ``observed`` records."""
    converted = []
    for row in rows:
        converted.append(
            {
                "symbol": row["symbol"],
                "start_date": _iso_date(row["date"], "component date"),
                "end_date": _iso_date(row["date"], "component date"),
                "quality": "observed",
                "source_as_of": retrieved_at,
                "weight": row["weight"],
            }
        )
    return validate_universe_records(converted)


def serialize_pit_csv(records: Iterable[Mapping]) -> bytes:
    canonical = validate_universe_records(records)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=PIT_CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in canonical:
        writer.writerow(
            {
                "symbol": row["symbol"],
                "start_date": row["start_date"],
                "end_date": row["end_date"],
                "quality": row["quality"],
                "source_as_of": row["source_as_of"],
                "weight": format(row["weight"], ".17g"),
            }
        )
    return stream.getvalue().encode("utf-8")


def _download_legacy_xls(client: object, source_id: str) -> tuple[bytes, str]:
    if not _HEX_64_RE.fullmatch(source_id):
        raise ValueError("Source id must be a lowercase SHA-256-sized identifier")
    base_url = getattr(client, "base_url", "")
    session = getattr(client, "session", None)
    if not isinstance(base_url, str) or not base_url or session is None:
        raise ValueError("SDK client must expose base_url and session for raw source download")
    route = f"{SOURCE_DOWNLOAD_ROUTE}/{source_id}"
    url = base_url.rstrip("/") + "/" + route
    response = session.get(
        url,
        timeout=getattr(client, "timeout", 60),
        headers=getattr(client, "headers", None) or None,
    )
    if not 200 <= response.status_code < 300:
        raise RuntimeError(f"Original index-weight source download failed with HTTP {response.status_code}")
    payload = response.content
    if not payload.startswith(OLE_MAGIC):
        raise ValueError("Original source is not the expected OLE/legacy-XLS binary")
    return payload, route


def _fetch_complete_sdk_pages(method: object, spec: Mapping) -> list:
    """Handle the live index_weights envelope without truncating raw all-pages.

    The SDK's generic raw-pagination stop condition does not recognize the
    ``index_weights`` field.  Its first raw page is still useful: read the
    server-declared total and explicitly request each remaining SDK page.
    """
    raw_result = method(
        index_code=spec["index_code"],
        date=spec["date"],
        page_size=100,
        all_pages=True,
        max_pages=4,
        raw=True,
    )
    pages = list(raw_result) if isinstance(raw_result, list) else [raw_result]
    if len(pages) == 1:
        container, _ = _page_records(pages[0])
        pagination = _pagination(pages[0], container)
        required_pages = pagination["pages"]
        if required_pages > 4:
            raise ValueError("Snapshot requires more than the allowed four SDK pages")
        for page_number in range(2, required_pages + 1):
            next_page = method(
                index_code=spec["index_code"],
                date=spec["date"],
                page=page_number,
                page_size=100,
                raw=True,
            )
            pages.append(next_page)
    return pages


def _parse_specs(specs: Iterable[Mapping]) -> list[dict]:
    parsed = []
    identities: set[tuple[str, str]] = set()
    for spec in specs:
        if not isinstance(spec, Mapping):
            raise ValueError("Every snapshot specification must be a mapping")
        unexpected = set(spec) - _SPEC_FIELDS
        if unexpected:
            raise ValueError("Unexpected snapshot specification fields")
        index_code = spec.get("index_code")
        date = _date8(spec.get("date"), "snapshot specification date")
        expected_count = spec.get("expected_count")
        if not isinstance(index_code, str) or not re.fullmatch(r"[0-9]{6}", index_code):
            raise ValueError("Snapshot index_code must be a six-digit string")
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 1:
            raise ValueError("Snapshot expected_count must be a positive integer")
        for field in ("expected_source_id", "expected_ole_sha256"):
            value = spec.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{field} must be a string")
            if value is not None and not _HEX_64_RE.fullmatch(value):
                raise ValueError(f"{field} must be a lowercase SHA-256-sized value")
        identity = (index_code, date)
        if identity in identities:
            raise ValueError("Duplicate snapshot index/date specification")
        identities.add(identity)
        parsed.append(dict(spec, date=date))
    if not parsed:
        raise ValueError("At least one snapshot specification is required")
    parsed.sort(key=lambda spec: (spec["index_code"], spec["date"]))
    return parsed


def collect_snapshots(client: object, output_root: str | Path, specs: Iterable[Mapping]) -> dict:
    """Fetch, verify and write independent real observations via the SDK client.

    All remote evidence is validated before any artifact is written.  Original
    workbook cells are neither parsed nor compared against the decoded API rows.
    """
    parsed_specs = _parse_specs(specs)
    root = Path(output_root).resolve()
    credentials = _credentials(client)
    fetched = []
    # Fetch and verify everything before writing a partial success bundle.
    for spec in parsed_specs:
        method = getattr(client, "index_weight_list", None)
        if not callable(method):
            raise ValueError("SDK client lacks index_weight_list")
        raw_pages = _fetch_complete_sdk_pages(method, spec)
        api_retrieved_at = _utc_timestamp()
        rows = validate_snapshot_pages(
            raw_pages,
            index_code=spec["index_code"],
            snapshot_date=spec["date"],
            expected_count=spec["expected_count"],
            expected_source_id=spec.get("expected_source_id"),
        )
        source_id = rows[0]["url_hash"]
        source_bytes, source_route = _download_legacy_xls(client, source_id)
        source_retrieved_at = _utc_timestamp()
        source_sha256 = sha256_bytes(source_bytes)
        expected_ole_sha256 = spec.get("expected_ole_sha256")
        if expected_ole_sha256 is not None and source_sha256 != expected_ole_sha256:
            raise ValueError("Original OLE bytes do not match the independently verified binary hash")
        _assert_bytes_have_no_credentials(source_bytes, credentials)
        fetched.append(
            {
                "spec": spec,
                "raw_pages": raw_pages,
                "rows": rows,
                "records": to_pit_records(rows, api_retrieved_at),
                "api_retrieved_at": api_retrieved_at,
                "source_retrieved_at": source_retrieved_at,
                "source_id": source_id,
                "source_route": source_route,
                "source_bytes": source_bytes,
                "source_sha256": source_sha256,
            }
        )
    all_records = validate_universe_records([row for item in fetched for row in item["records"]])
    csv_payload = serialize_pit_csv(all_records)
    csv_path = root / "observations.csv"
    _atomic_write(csv_path, csv_payload, credentials)
    loaded = load_universe_csv(csv_path)
    if loaded != all_records:
        raise ValueError("PIT CSV round-trip changed the validated observation records")
    artifacts: list[dict] = []

    def record_artifact(path: Path, payload: bytes) -> dict:
        _atomic_write(path, payload, credentials)
        artifact = {
            "path": str(path),
            "relative_path": path.relative_to(root).as_posix(),
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
        }
        artifacts.append(artifact)
        return artifact

    csv_checksum = sha256_bytes(csv_path.read_bytes())
    artifacts.append(
        {
            "path": str(csv_path),
            "relative_path": "observations.csv",
            "bytes": csv_path.stat().st_size,
            "sha256": csv_checksum,
        }
    )
    snapshot_reports = []
    for item in fetched:
        spec = item["spec"]
        index_code = spec["index_code"]
        date = spec["date"]
        stem = f"{index_code}_{date}"
        raw_path = root / "raw" / f"{stem}.api_pages.json"
        raw_artifact = record_artifact(raw_path, _json_bytes(item["raw_pages"], credentials))
        source_path = root / "raw" / f"{stem}.legacy_xls"
        source_artifact = record_artifact(source_path, item["source_bytes"])
        instrument_name = f"index_{stem}"
        instrument = render_instruments(
            item["records"],
            root / "provider",
            instrument_name,
            False,
            start_date=_iso_date(date),
            end_date=_iso_date(date),
            mode="pit",
        )
        if instrument["rows"] != spec["expected_count"]:
            raise ValueError("Rendered instrument row count differs from validated API rows")
        instrument_payload = Path(instrument["path"]).read_bytes()
        if sha256_bytes(instrument_payload) != instrument["sha256"]:
            raise ValueError("Rendered instrument hash verification failed")
        artifacts.append(
            {
                "path": instrument["path"],
                "relative_path": f"provider/{instrument['relative_path']}",
                "bytes": len(instrument_payload),
                "sha256": instrument["sha256"],
            }
        )
        snapshot_reports.append(
            {
                "index_code": index_code,
                "date": date,
                "valid_time": _iso_date(date),
                "membership_segment": "single_day_inclusive",
                "api": {
                    "route": INDEX_WEIGHT_ROUTE,
                    "page_size_request": 100,
                    "max_pages_request": 4,
                    "pagination_mode": "raw_all_pages_plus_explicit_sdk_pages_for_index_weights_envelope",
                    "page_count": len(item["raw_pages"]),
                    "reported_total": spec["expected_count"],
                    "actual_rows": len(item["rows"]),
                    "unique_component_codes": len({row["component_code"] for row in item["rows"]}),
                    "raw_response": raw_artifact,
                    "retrieved_at": item["api_retrieved_at"],
                },
                "pit_observations": len(item["records"]),
                "quality": "observed",
                "source_as_of": item["api_retrieved_at"],
                "source_as_of_meaning": "actual API retrieval timestamp, not an official publication timestamp",
                "official_publication_time": "unknown_not_asserted",
                "original_source": {
                    "source_id": item["source_id"],
                    "download_route": item["source_route"],
                    "retrieved_at": item["source_retrieved_at"],
                    "storage_extension": ".legacy_xls",
                    "observed_container": "OLE compound file / legacy XLS signature",
                    "magic_hex": OLE_MAGIC.hex().upper(),
                    "file": source_artifact,
                    "cells_decoded": False,
                    "independent_cell_level_cross_check": "not_performed_no_decoder_available",
                },
                "instrument": instrument,
            }
        )
    start_date = min(item["spec"]["date"] for item in fetched)
    end_date = max(item["spec"]["date"] for item in fetched)
    strict_gate = {
        "start_date": _iso_date(start_date),
        "end_date": _iso_date(end_date),
        "require_complete_history": True,
        "passed": False,
        "error": None,
    }
    try:
        filter_universe(all_records, start_date, end_date, require_complete_history=True)
    except ValueError as exc:
        strict_gate["error"] = str(exc)
    else:
        if start_date != end_date:
            raise ValueError("Independent snapshots unexpectedly passed the continuous-history gate")
        strict_gate["passed"] = True
    expected_total = sum(spec["expected_count"] for spec in parsed_specs)
    result = {
        "schema_version": "ftshare-qlib-independent-pit-snapshots-1.0",
        "status": "real_api_records_validated_original_ole_bytes_retained_cells_not_decoded",
        "fixture": False,
        "evidence_scope": "independent_single_day_observation_snapshots_not_continuous_constituent_history",
        "api": {
            "snapshot_count": len(fetched),
            "expected_rows_total": expected_total,
            "actual_rows_total": len(all_records),
            "per_snapshot_actual_rows": {item["spec"]["date"]: len(item["rows"]) for item in fetched},
            "per_snapshot_pit_rows": {item["spec"]["date"]: len(item["records"]) for item in fetched},
        },
        "csv": {
            "path": str(csv_path),
            "relative_path": "observations.csv",
            "fields": list(PIT_CSV_FIELDS),
            "rows": len(loaded),
            "sha256": csv_checksum,
            "round_trip_load_validate": "passed",
        },
        "snapshots": snapshot_reports,
        "strict_interval_gate": strict_gate,
        "coverage": {
            "continuous_history_proven": False,
            "complete_official_constituent_history_proven": False,
            "independent_snapshot_dates": [_iso_date(item["spec"]["date"]) for item in fetched],
            "statement": "Only the listed valid-time observations are supported; no day between them is filled or inferred.",
        },
        "research_boundary": {
            "real_pit_interval_training_performed": False,
            "model_conclusions_made": False,
            "trading_or_external_publish_performed": False,
            "original_20etf_provider_or_reports_modified": False,
        },
        "limitations": [
            "API records are validated observations, not proof of an official publication/knowledge timestamp.",
            "Original OLE files are retained byte-for-byte; workbook cells were not decoded or independently cross-checked.",
            "Two observation dates cannot establish continuous membership history or official historical CSI300 coverage.",
            "Weights retain their API numeric meaning and were not normalized or rescaled.",
        ],
        "artifacts": artifacts,
        "hashes": {artifact["relative_path"]: artifact["sha256"] for artifact in artifacts},
        "credential_material_written": False,
        "report_self_hash": "not_applicable_observations_and_markdown_report_do_not_hash_themselves",
    }
    if len(all_records) != expected_total:
        raise ValueError("Combined observation count differs from expected API count")
    observations_path = root / "observations.json"
    _atomic_write(observations_path, _json_bytes(result, credentials), credentials)
    report_lines = [
        "# 独立指数权重快照采集报告",
        "",
        "- 证据类型：真实 FTShare API 单日 valid-time 观测，不是连续历史成分全集。",
        f"- API 总记录数：{len(all_records)}；CSV 行数：{len(loaded)}。",
        f"- CSV SHA-256：`{csv_checksum}`。",
        "- `quality=observed`；`source_as_of` 是实际取回时间，公告/知识时间未知。",
        "",
        "## 快照与文件",
        "",
    ]
    for snapshot in snapshot_reports:
        source = snapshot["original_source"]
        report_lines.extend(
            [
                f"### {snapshot['index_code']} / {snapshot['date']}",
                "",
                f"- API / PIT 行数：{snapshot['api']['actual_rows']} / {snapshot['pit_observations']}；分页：{snapshot['api']['page_count']}。",
                f"- 来源 ID：`{source['source_id']}`。",
                f"- 原始 OLE：`{source['file']['relative_path']}`，{source['file']['bytes']} bytes，SHA-256 `{source['file']['sha256']}`。",
                f"- 单日 instruments：`provider/{snapshot['instrument']['relative_path']}`，{snapshot['instrument']['rows']} 行，SHA-256 `{snapshot['instrument']['sha256']}`。",
                "- OLE 仅保存原始字节，未读取单元格，也未做工作簿独立对照。",
                "",
            ]
        )
    report_lines.extend(
        [
            "## 连续区间拒绝证据",
            "",
            f"- `require_complete_history=True`，{strict_gate['start_date']} 至 {strict_gate['end_date']}：`passed={strict_gate['passed']}`。",
            f"- 拒绝原因：`{strict_gate['error']}`。",
            "",
            "## 边界",
            "",
            "- 不声明连续 PIT 覆盖、官方公告时间或完整历史成分名单。",
            "- 未进行真实 PIT 历史区间训练，未形成模型结论，未交易或外发。",
            "- 原始 20ETF provider 与既有报告未修改；本目录独立保存。",
            "",
        ]
    )
    report_path = root / "report.md"
    _atomic_write(report_path, "\n".join(report_lines).encode("utf-8"), credentials)
    # Scan the just-written evidence again before acknowledging it to callers.
    for path in [csv_path, observations_path, report_path, *(Path(item["path"]) for item in artifacts)]:
        _assert_bytes_have_no_credentials(path.read_bytes(), credentials)
    result["observations_path"] = str(observations_path)
    result["markdown_report_path"] = str(report_path)
    return result


__all__ = [
    "INDEX_WEIGHT_ROUTE",
    "OLE_MAGIC",
    "PIT_CSV_FIELDS",
    "collect_snapshots",
    "map_component_symbol",
    "serialize_pit_csv",
    "sha256_bytes",
    "to_pit_records",
    "validate_snapshot_pages",
]
