"""Local, deterministic research orchestration with inspectable evidence.

This module is deliberately *not* an RD-Agent/AlphaLab integration.  It only
validates declared candidates and invokes a caller-supplied local Python
implementation.  It never calls an LLM, selects a winning model, publishes
signals, or places orders.  Metrics are data/model diagnostics, not performance
claims, rankings, returns, or investment recommendations.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
from typing import Any


RESEARCH_FLOW_SCHEMA_VERSION = "ftshare-research-flow-1.0"
STAGES = ("Specification", "Synthesis", "Implementation", "Validation", "Analysis")
STAGE_FILENAMES = {
    "Specification": "01_specification.json",
    "Synthesis": "02_synthesis.json",
    "Implementation": "03_implementation.json",
    "Validation": "04_validation.json",
    "Analysis": "05_analysis.json",
}
CANDIDATE_KINDS = ("day", "minute", "day_minute")
ALLOWED_MODELS = {"lightgbm", "linear", "ridge", "lasso", "elastic_net", "mean_baseline"}
MODEL_ALIASES = {"lgbm": "lightgbm", "light_gbm": "lightgbm", "ols": "linear"}
REDACTED = "[REDACTED]"

# These are declarations of data we do not have, not harmless alternative names.
_FORBIDDEN_FEATURE_PARTS = (
    "l2", "level2", "order_book", "orderbook", "order_queue", "bid_price",
    "ask_price", "bid_vol", "ask_vol", "best_bid", "best_ask", "market_depth",
    "tick_count", "trade_count", "actual_trade_count", "transaction_count",
    "deal_count", "entrust", "restoredframe", "restored_frame", "ex_adj_factor",
    "nav_adjustment_factor", "adjustment_factor", "hidden_label", "future_feature",
)
# Safe feature families from the day/minute contract and the established Alpha158
# naming convention.  A name still goes through the forbidden-field check first.
_ALLOWED_FEATURE_PREFIXES = (
    "ret_", "return_", "mom_", "day_", "minute_", "min_", "intraday_", "bar_",
    "realized_", "downside_", "drawdown_", "log_", "amount_", "turnover", "vol_",
    "price_nav_", "nav_", "share_", "vwap_", "close_", "open_", "high_", "low_",
    "pm_am_", "am_pm_", "feature_coverage", "quality_", "coverage_",
    "alpha", "kmid", "klen", "kup", "klow", "ksft", "roc", "ma", "std", "beta",
    "rsqr", "resi", "max", "min", "qtlu", "qtld", "slope", "variance", "skew",
    "kurt", "corr", "cord", "cnt", "vma", "vstd", "wvma", "vsump", "vsum",
)
_ALLOWED_EXACT_FEATURES = {
    "open", "high", "low", "close", "volume", "money", "vwap", "change", "factor",
    "raw_close", "raw_open", "raw_high", "raw_low", "raw_volume", "amplitude",
    "intraday_return", "intraday_ret", "turnover", "turnover_rate", "unit_nav",
    "fund_share", "price_nav_premium", "log_amount", "amount_log", "volatility20", "drawdown60", "downside20", "intraday",
}
_METRIC_FORBIDDEN_PARTS = (
    "guarantee", "annualized_return", "total_return", "strategy_return", "future_return",
    "sharpe", "sortino", "calmar", "cagr", "pnl", "profit", "roi", "ranking",
    "recommendation", "recommend", "best_candidate", "selected_candidate", "target_weight",
    "signal_weight", "order_", "live_signal", "backtest",
)
_SECRET_KEYS = {
    "apikey", "api_key", "token", "accesstoken", "access_token", "secret", "password",
    "passwd", "credential", "credentials", "authorization", "cookie", "privatekey",
    "private_key", "secretkey", "secret_key",
}


class _EvidenceError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ResearchSpec(Mapping[str, Any]):
    """A JSON-mapping-compatible, immutable handle to a completed specification."""

    report: dict[str, Any]
    specification_path: str | None = None
    _redactions: tuple[str, ...] = field(default_factory=tuple, repr=False, compare=False)

    def __getitem__(self, key: str) -> Any:
        return self.report[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.report)

    def __len__(self) -> int:
        return len(self.report)

    @property
    def config(self) -> dict[str, Any]:
        return self.report["parameters"]

    @property
    def candidates(self) -> list[dict[str, Any]]:
        return self.report["candidates"]

    @property
    def split(self) -> dict[str, Any]:
        return self.report["split"]

    @property
    def source_hash(self) -> str:
        return self.report["source_hash"]

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.report, ensure_ascii=False, allow_nan=False))


# ---------- JSON, redaction, dates, and hashes ----------


def _clone(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest_value(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _secret_key(key: Any) -> bool:
    normalized = re.sub(r"[^a-z0-9_]", "", str(key).lower())
    compact = normalized.replace("_", "")
    return normalized in _SECRET_KEYS or compact in {x.replace("_", "") for x in _SECRET_KEYS}


def _scrub_text(text: str, redactions: list[str] | tuple[str, ...]) -> str:
    result = text
    for secret in sorted({x for x in redactions if x}, key=len, reverse=True):
        result = result.replace(secret, REDACTED)
    # Redact URL credentials and common secret query arguments without persisting URLs' secrets.
    result = re.sub(r"(?i)(https?://)[^/\s:@]+:[^/\s@]+@", r"\1" + REDACTED + "@", result)
    result = re.sub(
        r"(?i)([?&](?:api[_-]?key|access[_-]?token|token|secret|password|signature)=)[^&\s]+",
        r"\1" + REDACTED,
        result,
    )
    return result


def _sanitize(value: Any, redactions: list[str] | None = None) -> Any:
    collected = redactions if redactions is not None else []
    if isinstance(value, Mapping):
        output = {}
        for key, item in value.items():
            name = str(key)
            if _secret_key(name):
                if item not in (None, "", [], {}):
                    collected.append(str(item))
                output[name] = REDACTED
            else:
                output[name] = _sanitize(item, collected)
        return output
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, collected) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str):
        return _scrub_text(value, collected)
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite numeric values are not valid research JSON")
        return value
    # numpy scalar support without importing numpy into this lightweight module.
    if hasattr(value, "item") and callable(value.item):
        return _sanitize(value.item(), collected)
    raise TypeError(f"Unsupported value in research JSON: {type(value).__name__}")


def _parse_day(value: Any, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError(f"{field_name} must be YYYYMMDD or YYYY-MM-DD")
    text = str(value).strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(text, fmt).date()
            if (fmt == "%Y%m%d" and len(text) != 8) or (fmt == "%Y-%m-%d" and len(text) != 10):
                continue
            return parsed
        except ValueError:
            continue
    raise ValueError(f"{field_name} must be a real date in YYYYMMDD or YYYY-MM-DD form")


def _iso(day: date) -> str:
    return day.isoformat()


def _positive_int(value: Any, field_name: str, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    if value < 0 or (value == 0 and not allow_zero):
        comparator = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field_name} must be {comparator}")
    return value


def _finite_nonnegative(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be a finite non-negative number")
    return float(value)


def _range(start: date, end: date) -> dict[str, str]:
    return {"start": _iso(start), "end": _iso(end)}


def _new_evidence_error(code: str, message: str) -> _EvidenceError:
    return _EvidenceError(code, message)


# ---------- Source and specification ----------


def _source_file(path_value: Any, role: str, base: Path | None = None) -> dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.is_absolute() and base is not None:
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Declared source file does not exist: {path}")
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"Declared source file is empty: {path}")
    return {
        "path": str(path), "role": role, "bytes": size, "sha256": _sha256_path(path),
        "content_type": "application/json" if path.suffix.lower() == ".json" else "application/octet-stream",
    }


def _directory_fingerprint(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        raise ValueError(f"Declared dataset_dir is not a directory: {path}")
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    for file_path in sorted((p for p in path.rglob("*") if p.is_file()), key=lambda p: p.relative_to(path).as_posix()):
        relative = file_path.relative_to(path).as_posix().encode("utf-8")
        file_hash = _sha256_path(file_path)
        size = file_path.stat().st_size
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(file_hash))
        digest.update(size.to_bytes(8, "big"))
        file_count += 1
        total_bytes += size
    return {"path": str(path.resolve()), "role": "dataset_dir", "kind": "directory_fingerprint_v1", "file_count": file_count, "bytes": total_bytes, "sha256": digest.hexdigest()}


def _build_source(config: Mapping[str, Any]) -> dict[str, Any]:
    declared = config.get("source", {})
    if declared is None:
        declared = {}
    if not isinstance(declared, Mapping):
        raise ValueError("source must be an object")
    dataset_value = declared.get("dataset_dir", config.get("dataset_dir"))
    feature_value = declared.get("feature_files", config.get("feature_files", []))
    if dataset_value is None and not feature_value:
        raise ValueError("A dataset_dir and/or feature_files source reference is required")
    dataset = _directory_fingerprint(Path(dataset_value).expanduser().resolve()) if dataset_value is not None else None
    files: list[dict[str, Any]] = []
    if isinstance(feature_value, Mapping):
        iterable = [(str(role), value) for role, value in feature_value.items()]
    elif isinstance(feature_value, (str, Path)):
        iterable = [("feature_file", feature_value)]
    elif isinstance(feature_value, (list, tuple)):
        iterable = []
        for index, value in enumerate(feature_value):
            if isinstance(value, Mapping):
                path = value.get("path", value.get("file"))
                iterable.append((str(value.get("role", f"feature_file_{index}")), path))
            else:
                iterable.append((f"feature_file_{index}", value))
    else:
        raise ValueError("feature_files must be a path, list, or role-to-path object")
    base = Path(dataset_value).expanduser().resolve() if dataset_value is not None else None
    for role, value in iterable:
        if value is None:
            raise ValueError(f"Missing path for source feature file role {role}")
        files.append(_source_file(value, role, base))
    return {
        "dataset_dir": dataset,
        "feature_files": files,
        "source_as_of": declared.get("source_as_of", config.get("source_as_of")),
        "embedding": "references_only_no_market_rows_embedded",
    }


def _feature_name_allowed(name: Any) -> bool:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,127}", name):
        return False
    lowered = name.lower()
    if any(part in lowered for part in _FORBIDDEN_FEATURE_PARTS):
        return False
    return lowered in _ALLOWED_EXACT_FEATURES or lowered.startswith(_ALLOWED_FEATURE_PREFIXES)


def _check_feature_name(name: Any, context: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"{context} contains a non-string feature")
    lowered = name.lower()
    if any(part in lowered for part in _FORBIDDEN_FEATURE_PARTS):
        raise ValueError(f"{context} declares unavailable, stale, or fabricated L2/feature data: {name}")
    if not _feature_name_allowed(name):
        raise ValueError(f"{context} contains a feature outside the allowed day/minute/Alpha158 families: {name}")
    return name


def _scan_forbidden_declarations(value: Any, path: tuple[str, ...] = ()) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            lowered = str(key).lower()
            current = (*path, lowered)
            if any(part in lowered for part in ("l2", "level2", "order_book", "orderbook")):
                raise ValueError(f"Fabricated L2 declaration is forbidden at {'.'.join(current)}")
            _scan_forbidden_declarations(item, current)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _scan_forbidden_declarations(item, (*path, str(index)))
    elif isinstance(value, str) and any(token in ".".join(path) for token in ("feature", "field", "column")):
        # ``feature_files`` values are filesystem locations, never feature
        # declarations. Random temp directories can themselves contain "l2"
        # or another marker; they must not make an otherwise valid run flaky.
        # Actual names in candidates/features still go through both checks.
        path_keys = {"path", "file", "file_path", "dataset_dir", "directory", "dir"}
        if "feature_files" in path or (path and path[-1] in path_keys) or "/" in value or "\\" in value:
            return
        lowered = value.lower()
        if any(part in lowered for part in _FORBIDDEN_FEATURE_PARTS):
            raise ValueError(f"Forbidden stale/L2 feature declaration at {'.'.join(path)}: {value}")


def _normalise_model(candidate: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    value = candidate.get("model", candidate.get("model_name"))
    parameters = candidate.get("model_parameters", {})
    if isinstance(value, Mapping):
        parameters = value.get("parameters", parameters)
        value = value.get("name", value.get("type"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Each candidate must declare a local model")
    model = MODEL_ALIASES.get(value.strip().lower(), value.strip().lower())
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Model is not in the local deterministic allowlist: {value}")
    if not isinstance(parameters, Mapping):
        raise ValueError("model_parameters must be an object")
    return model, dict(parameters)


def _normalise_candidate(value: Any, index: int, split: Mapping[str, Any], default_features: Any = None) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Each candidate must be an object")
    candidate = dict(value)
    candidate_id = candidate.get("candidate_id", candidate.get("id", candidate.get("name", f"candidate_{index:03d}")))
    if not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", candidate_id):
        raise ValueError("candidate_id must be a stable 1-64 character identifier")
    kind = str(candidate.get("kind", candidate.get("mode", "day"))).lower()
    if kind not in CANDIDATE_KINDS:
        raise ValueError(f"Unsupported candidate kind {kind}; expected day, minute, or day_minute")
    model, model_parameters = _normalise_model(candidate)
    features = candidate.get("feature_columns", candidate.get("features", default_features))
    if isinstance(features, Mapping):
        features = [*features.get("day", []), *features.get("minute", [])]
    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError(f"Candidate {candidate_id} must declare real feature_columns")
    feature_columns = [_check_feature_name(item, f"candidate {candidate_id}") for item in features]
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError(f"Candidate {candidate_id} contains duplicate feature columns")
    known = {"candidate_id", "id", "name", "kind", "mode", "model", "model_name", "model_parameters", "features", "feature_columns"}
    extras = {key: item for key, item in candidate.items() if key not in known}
    return {
        "candidate_id": candidate_id,
        "kind": kind,
        "model": model,
        "model_parameters": model_parameters,
        "feature_columns": feature_columns,
        "parameters": extras,
        "split": _clone(split),
        "evaluation_only": True,
        "auto_select": False,
    }


def _spec_source_hash(report: Mapping[str, Any]) -> str:
    body = dict(report)
    body.pop("source_hash", None)
    return _digest_value(body)


def _provenance() -> dict[str, Any]:
    module = Path(__file__).resolve()
    return {
        "orchestration": "local_deterministic_python",
        "external_rd_agent_called": False,
        "external_alpha_lab_called": False,
        "llm_called": False,
        "auto_select_best": False,
        "orders_enabled": False,
        "external_publish_enabled": False,
        "module": _source_file(module, "research_flow_source"),
    }


def _stage_base(spec: ResearchSpec, stage: str) -> dict[str, Any]:
    return {
        "schema_version": RESEARCH_FLOW_SCHEMA_VERSION,
        "stage": stage,
        "state": "completed",
        "completed": True,
        "source": _clone(spec.report["source"]),
        "source_hash": spec.source_hash,
        "parameters": _clone(spec.report["parameters"]),
        "schema": _clone(spec.report["schema"]),
        "provenance": _clone(spec.report["provenance"]),
        "bitemporal": _clone(spec.report["bitemporal"]),
        "restoredFrames": _clone(spec.report["restoredFrames"]),
        "failure_reasons": [],
    }


def create_specification(
    config: Mapping[str, Any],
    output_dir: str | Path | None = None,
    *,
    out_dir: str | Path | None = None,
    today: str | int | date | datetime | None = None,
) -> ResearchSpec:
    """Validate and redact config, hash sources, and optionally write stage 01.

    Dates use the caller's local calendar, not a network/service clock.  ``today``
    is an explicit test hook; production calls default to ``date.today()``.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    if output_dir is not None and out_dir is not None and Path(output_dir) != Path(out_dir):
        raise ValueError("Pass only one of output_dir and out_dir")
    output = Path(output_dir or out_dir) if (output_dir or out_dir) else None
    redactions: list[str] = []
    clean = _sanitize(config, redactions)
    _scan_forbidden_declarations(clean)

    schema_declared = clean.get("schema_version", RESEARCH_FLOW_SCHEMA_VERSION)
    if schema_declared not in {RESEARCH_FLOW_SCHEMA_VERSION, "ftshare-research-1.0", "1.0", "v1"}:
        raise ValueError(f"Unsupported research schema_version: {schema_declared}")
    for flag in ("orders_enabled", "external_publish_enabled"):
        value = clean.get(flag, False)
        if not isinstance(value, bool):
            raise ValueError(f"{flag} must be boolean false")
        if value:
            raise ValueError(f"{flag}=true is outside this offline research boundary")

    start = _parse_day(clean.get("start_date"), "start_date")
    end = _parse_day(clean.get("end_date"), "end_date")
    if start > end:
        raise ValueError("start_date must not be after end_date")
    current_day = _parse_day(today, "today") if today is not None else date.today()
    if end > current_day or start > current_day:
        raise ValueError("Future research ranges are forbidden")

    research = clean.get("research")
    if not isinstance(research, Mapping):
        raise ValueError("research must contain train_end, validation_end, test_end and label_horizon")
    train_end = _parse_day(research.get("train_end"), "research.train_end")
    validation_end = _parse_day(research.get("validation_end"), "research.validation_end")
    test_end = _parse_day(research.get("test_end"), "research.test_end")
    if not (start <= train_end < validation_end < test_end <= end):
        raise ValueError("Required split is start_date <= train_end < validation_end < test_end <= end_date")
    if test_end != end:
        raise ValueError("research.test_end must equal end_date so the test tail is not silently discarded")
    if train_end < start or validation_end > current_day or test_end > current_day:
        raise ValueError("Split dates may not be in the future")
    horizon_value = research.get("label_horizon", clean.get("label_horizon"))
    horizon = _positive_int(horizon_value, "research.label_horizon")
    label = clean.get("label", {})
    if label is not None and not isinstance(label, Mapping):
        raise ValueError("label must be an object when provided")
    label = label or {}
    label_column = clean.get("label_column", label.get("column", f"return_{horizon}"))
    if not isinstance(label_column, str) or not label_column or label_column.upper() == "NULL":
        raise ValueError("A real label_column is required; missing labels are not accepted")
    if label.get("horizon", horizon) != horizon:
        raise ValueError("label.horizon must equal research.label_horizon")

    minute = clean.get("minute", {})
    if minute is None:
        minute = {}
    if not isinstance(minute, Mapping):
        raise ValueError("minute must be an object with start/end")
    minute_start_value = minute.get("start")
    minute_end_value = minute.get("end")
    if (minute_start_value is None) != (minute_end_value is None):
        raise ValueError("minute.start and minute.end must be provided together")
    if minute_start_value is not None:
        minute_start = _parse_day(minute_start_value, "minute.start")
        minute_end = _parse_day(minute_end_value, "minute.end")
        if minute_start > minute_end or minute_start < start or minute_end > end:
            raise ValueError("minute range must be ordered and inside start_date/end_date")
        if minute_end > current_day:
            raise ValueError("Future minute ranges are forbidden")
        minute_range: dict[str, str] | None = _range(minute_start, minute_end)
    else:
        minute_range = None

    split = {
        "dataset": _range(start, end),
        "minute": minute_range,
        "train": _range(start, train_end),
        "validation": _range(train_end + timedelta(days=1), validation_end),
        "test": _range(validation_end + timedelta(days=1), test_end),
        "label_horizon": horizon,
        "label_column": label_column,
        "shared_by_all_candidates": True,
    }
    universe = clean.get("universe")
    if not isinstance(universe, (list, tuple)) or not universe:
        raise ValueError("universe must be a nonempty list")
    if any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", item) for item in universe):
        raise ValueError("universe entries must be simple nonempty security identifiers")
    if len(set(universe)) != len(universe):
        raise ValueError("universe contains duplicates")
    seed = _positive_int(clean.get("seed"), "seed", allow_zero=True)
    top_k = _positive_int(clean.get("top_k"), "top_k")
    commission = _finite_nonnegative(clean.get("commission"), "commission")
    slippage = _finite_nonnegative(clean.get("slippage_bps"), "slippage_bps")
    rebalance = clean.get("rebalance")
    if isinstance(rebalance, bool) or not isinstance(rebalance, (int, str)):
        raise ValueError("rebalance must be a positive integer or daily/weekly/monthly")
    if isinstance(rebalance, int):
        _positive_int(rebalance, "rebalance")
    elif rebalance not in {"daily", "weekly", "monthly"}:
        raise ValueError("rebalance must be a positive integer or daily/weekly/monthly")

    source = _build_source(clean)
    candidate_values = clean.get("candidates", research.get("candidates"))
    default_features = clean.get("feature_columns", clean.get("features"))
    if candidate_values is None:
        if "candidate" in clean:
            candidate_values = [clean["candidate"]]
        elif "model" in clean or "model_name" in clean:
            candidate_values = [{key: clean[key] for key in ("candidate_id", "kind", "mode", "model", "model_name", "model_parameters", "features", "feature_columns") if key in clean}]
        else:
            raise ValueError("At least one existing candidate must be declared; synthesis never invents candidates")
    if not isinstance(candidate_values, (list, tuple)) or not candidate_values:
        raise ValueError("candidates must be a nonempty list of existing declarations")
    candidates = [_normalise_candidate(item, index, split, default_features) for index, item in enumerate(candidate_values)]
    ids = [item["candidate_id"] for item in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate_id values must be unique")
    if any(item["kind"] in {"minute", "day_minute"} for item in candidates) and minute_range is None:
        raise ValueError("minute.start/end are required for minute and day_minute candidates")

    parameters = dict(clean)
    parameters.update({
        "schema_version": RESEARCH_FLOW_SCHEMA_VERSION,
        "orders_enabled": False,
        "external_publish_enabled": False,
        "label_column": label_column,
        "research": {**dict(research), "label_horizon": horizon, "train_end": _iso(train_end), "validation_end": _iso(validation_end), "test_end": _iso(test_end)},
        "commission": commission,
        "slippage_bps": slippage,
        "seed": seed,
        "top_k": top_k,
    })
    schema = {
        "report_schema": "research_flow_stage_v1",
        "stages": list(STAGES),
        "candidate_kinds": list(CANDIDATE_KINDS),
        "implementation_required": ["rows", "feature_columns", "train_range", "test_range", "label_tail_report", "metrics", "artifacts"],
        "artifact_required": ["path", "sha256", "bytes"],
        "label_tail_observation": {"required": ["date", "instrument_rows", "non_null_labels"], "count_equals_label_horizon": True},
        "metrics_policy": "data_and_model_diagnostics_only_no_return_no_ranking_no_recommendation",
        "bitemporal": {"valid_time": "declared observation interval", "knowledge_time": "declared source_as_of or null"},
        "restoredFrames": {"type": "object", "status": "not_used", "frames_type": "array"},
    }
    bitemporal = {
        "valid_time": _range(start, end),
        "knowledge_time": source.get("source_as_of"),
        "knowledge_time_basis": "declared_source_as_of" if source.get("source_as_of") is not None else "not_provided_not_inferred",
    }
    restored_frames = {
        "status": "not_used",
        "count": 0,
        "frames": [],
        "reason": "Only declared source files are used; no hidden downstream or restored frames are injected.",
    }
    report = {
        "schema_version": RESEARCH_FLOW_SCHEMA_VERSION,
        "stage": "Specification",
        "state": "completed",
        "completed": True,
        "source": source,
        "parameters": parameters,
        "split": split,
        "candidates": candidates,
        "schema": schema,
        "provenance": _provenance(),
        "bitemporal": bitemporal,
        "restoredFrames": restored_frames,
        "evidence": [*( [source["dataset_dir"]] if source["dataset_dir"] else []), *source["feature_files"]],
        "failure_reasons": [],
        "disclaimer": "Configuration and source evidence only; not a performance result, ranking, signal, or order.",
    }
    report["source_hash"] = _spec_source_hash(report)
    spec = ResearchSpec(report=report, _redactions=tuple(dict.fromkeys(redactions)))
    if output is not None:
        path = output.resolve() / STAGE_FILENAMES["Specification"]
        _atomic_write_json(path, report)
        spec = ResearchSpec(report=report, specification_path=str(path), _redactions=spec._redactions)
    return spec


# ---------- Synthesis and artifact/file evidence ----------


def _coerce_spec(value: ResearchSpec | Mapping[str, Any] | str | Path) -> ResearchSpec:
    if isinstance(value, ResearchSpec):
        spec = value
    else:
        path: Path | None = None
        if isinstance(value, (str, Path)):
            path = Path(value).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Specification file not found: {path}")
            raw = json.loads(path.read_text(encoding="utf-8"))
        elif isinstance(value, Mapping):
            raw = dict(value)
        else:
            raise TypeError("specification must be ResearchSpec, a mapping, or a stage-01 JSON path")
        if not isinstance(raw, dict):
            raise ValueError("Specification JSON must be an object")
        spec = ResearchSpec(report=raw, specification_path=str(path) if path else None)
    report = spec.report
    if report.get("stage") != "Specification" or report.get("completed") is not True:
        raise ValueError("A completed Specification is required")
    if report.get("source_hash") != _spec_source_hash(report):
        raise ValueError("Specification content/source_hash mismatch; possible tampering")
    # Recheck actual source content at every new run, not merely its previous path.
    source = report.get("source", {})
    directory = source.get("dataset_dir")
    if directory:
        actual = _directory_fingerprint(Path(directory["path"]))
        if actual["sha256"] != directory.get("sha256") or actual["file_count"] != directory.get("file_count"):
            raise ValueError("dataset_dir content differs from the Specification hash")
    for descriptor in source.get("feature_files", []):
        actual = _source_file(descriptor["path"], descriptor.get("role", "feature_file"))
        if actual["sha256"] != descriptor.get("sha256") or actual["bytes"] != descriptor.get("bytes"):
            raise ValueError(f"Source feature file differs from Specification: {descriptor['path']}")
    return spec


def _write_specification_if_needed(spec: ResearchSpec, output: Path) -> Path:
    path = output / STAGE_FILENAMES["Specification"]
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if loaded != spec.report:
            raise _EvidenceError("specification_tampered", "Existing stage-01 file differs from the supplied Specification")
    else:
        _atomic_write_json(path, spec.report)
    if spec.specification_path and Path(spec.specification_path).resolve() != path.resolve():
        original = Path(spec.specification_path)
        if original.is_file() and json.loads(original.read_text(encoding="utf-8")) != spec.report:
            raise _EvidenceError("specification_tampered", "Original stage-01 file content changed")
    return path


def create_synthesis(
    specification: ResearchSpec | Mapping[str, Any] | str | Path,
    output_dir: str | Path | None = None,
    *,
    out_dir: str | Path | None = None,
    candidate_id: str | None = None,
) -> dict[str, Any]:
    """Materialize stage 02 from existing candidates; never generates new ones."""
    spec = _coerce_spec(specification)
    if output_dir is not None and out_dir is not None and Path(output_dir) != Path(out_dir):
        raise ValueError("Pass only one of output_dir and out_dir")
    if output_dir is None and out_dir is None:
        if not spec.specification_path:
            raise ValueError("output_dir is required when the Specification is memory-only")
        output = Path(spec.specification_path).parent
    else:
        output = Path(output_dir or out_dir).resolve()  # type: ignore[arg-type]
    output.mkdir(parents=True, exist_ok=True)
    spec_path = _write_specification_if_needed(spec, output)
    candidates = spec.candidates
    if candidate_id is not None:
        candidates = [item for item in candidates if item["candidate_id"] == candidate_id]
        if not candidates:
            raise ValueError(f"Candidate is not declared in the Specification: {candidate_id}")
    plans = [{
        "candidate_id": item["candidate_id"],
        "kind": item["kind"],
        "model": item["model"],
        "feature_columns": list(item["feature_columns"]),
        "split": _clone(spec.split),
        "required_evidence": list(spec.report["schema"]["implementation_required"]),
        "selection_status": "declared_existing_candidate_only",
        "auto_select": False,
    } for item in candidates]
    report = _stage_base(spec, "Synthesis")
    report.update({
        "candidate_plans": plans,
        "candidate_count": len(plans),
        "new_evidence": {"candidate_plan_sha256": _digest_value(plans), "derived_from_source_hash": spec.source_hash},
        "evidence": [{**_source_file(spec_path, "specification"), "role": "specification"}],
        "disclaimer": "Existing-candidate execution plan only; no LLM synthesis, new candidates, selection, or orders.",
    })
    _atomic_write_json(output / STAGE_FILENAMES["Synthesis"], report)
    return report


def _artifact_reference(value: Any, artifact_dir: Path, default_role: str = "implementation_artifact") -> dict[str, Any]:
    expected_hash = None
    role = default_role
    if isinstance(value, (str, Path)):
        raw_path = value
    elif isinstance(value, Mapping):
        raw_path = value.get("path", value.get("file"))
        expected_hash = value.get("sha256", value.get("content_sha256"))
        role = str(value.get("role", default_role))
    else:
        raise _EvidenceError("invalid_artifact", "Each artifact must be a path or an object containing path")
    if raw_path is None:
        raise _EvidenceError("missing_artifact_path", "Artifact path is missing")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = artifact_dir / path
    path = path.resolve()
    if not path.is_file():
        raise _EvidenceError("missing_artifact", f"Implementation artifact is not a file: {path}")
    if path.stat().st_size <= 0:
        raise _EvidenceError("empty_artifact", f"Implementation artifact is empty: {path}")
    actual_hash = _sha256_path(path)
    if expected_hash is not None and (not isinstance(expected_hash, str) or expected_hash.lower() != actual_hash):
        raise _EvidenceError("artifact_hash_mismatch", f"Artifact hash differs from implementation declaration: {path.name}")
    return {
        "path": str(path), "role": role, "bytes": path.stat().st_size, "sha256": actual_hash,
        "content_type": "application/json" if path.suffix.lower() == ".json" else "application/octet-stream",
    }


def _result_artifacts(result: Mapping[str, Any], artifact_dir: Path) -> list[dict[str, Any]]:
    values = result.get("artifacts", result.get("artifact", result.get("artifact_path")))
    if values is None:
        raise _EvidenceError("missing_artifacts", "Implementation must return at least one real artifact")
    if isinstance(values, Mapping) and not ("path" in values or "file" in values):
        iterable = []
        for role, value in values.items():
            if isinstance(value, Mapping):
                iterable.append({**value, "role": value.get("role", role)})
            else:
                iterable.append({"path": value, "role": role})
    elif isinstance(values, (list, tuple)):
        iterable = list(values)
    else:
        iterable = [values]
    if not iterable:
        raise _EvidenceError("missing_artifacts", "Implementation artifact list is empty")
    references = [_artifact_reference(item, artifact_dir) for item in iterable]
    paths = [item["path"] for item in references]
    if len(set(paths)) != len(paths):
        raise _EvidenceError("duplicate_artifacts", "Implementation artifact paths must be distinct")
    return references


def _verify_reference(reference: Mapping[str, Any]) -> dict[str, Any]:
    return _artifact_reference(reference, Path(reference["path"]).parent, str(reference.get("role", "evidence")))


def _invoke_implementation(function: Callable[..., Any], spec: ResearchSpec, candidate: Mapping[str, Any], artifact_dir: Path) -> Any:
    """Invoke exactly once, supporting named and ordinary positional callbacks."""
    if not callable(function):
        raise _EvidenceError("invalid_callback", "implementation_fn must be callable")
    signature = inspect.signature(function)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    fallback = [spec.to_dict(), dict(candidate), artifact_dir]
    spec_names = {"specification", "spec", "research_spec", "config", "research_config"}
    candidate_names = {"candidate", "candidate_spec", "candidate_config", "declaration"}
    dir_names = {"artifact_dir", "output_dir", "out_dir", "work_dir", "run_dir"}
    position = 0
    has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    if has_var_kwargs:
        return function(specification=spec.to_dict(), candidate=dict(candidate), artifact_dir=artifact_dir)
    for parameter in signature.parameters.values():
        name = parameter.name.lower()
        if name in spec_names:
            value = spec.to_dict()
        elif name in candidate_names:
            value = dict(candidate)
        elif name in dir_names:
            value = artifact_dir
        elif parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            args.extend(fallback[position:])
            position = len(fallback)
            continue
        elif position < len(fallback):
            value = fallback[position]
        elif parameter.default is not inspect.Parameter.empty:
            continue
        else:
            raise _EvidenceError("invalid_callback_signature", f"Cannot supply required callback parameter {parameter.name}")
        position += 1
        if parameter.kind == inspect.Parameter.KEYWORD_ONLY:
            kwargs[parameter.name] = value
        else:
            args.append(value)
    return function(*args, **kwargs)


# ---------- Validation of implementation evidence ----------


def _parse_result_range(value: Any, name: str) -> tuple[date, date]:
    if isinstance(value, Mapping):
        start = value.get("start", value.get("start_date"))
        end = value.get("end", value.get("end_date"))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        start, end = value
    else:
        raise _EvidenceError("invalid_time_range", f"{name} must contain start and end")
    try:
        start_day = _parse_day(start, f"{name}.start")
        end_day = _parse_day(end, f"{name}.end")
    except ValueError as exc:
        raise _EvidenceError("invalid_time_range", str(exc)) from exc
    if start_day > end_day:
        raise _EvidenceError("invalid_time_range", f"{name}.start is after {name}.end")
    return start_day, end_day


def _metrics_diagnostics(value: Any, path: str = "metrics") -> None:
    if not isinstance(value, Mapping) or not value:
        raise _EvidenceError("invalid_metrics", "metrics must be a nonempty diagnostics dictionary")
    for key, item in value.items():
        if not isinstance(key, str):
            raise _EvidenceError("invalid_metrics", "metric names must be strings")
        lowered = key.lower()
        if any(part in lowered for part in _METRIC_FORBIDDEN_PARTS):
            raise _EvidenceError("non_diagnostic_metric", f"Metric is a performance/ranking/order claim, not a data diagnostic: {key}")
        current = f"{path}.{key}"
        if isinstance(item, Mapping):
            _metrics_diagnostics(item, current)
        elif isinstance(item, (list, tuple)):
            for entry in item:
                if isinstance(entry, float) and not math.isfinite(entry):
                    raise _EvidenceError("invalid_metrics", f"Non-finite value at {current}")
        elif isinstance(item, float) and not math.isfinite(item):
            raise _EvidenceError("invalid_metrics", f"Non-finite value at {current}")
        elif item is not None and not isinstance(item, (str, int, float, bool)):
            raise _EvidenceError("invalid_metrics", f"Unsupported diagnostic value at {current}")


def _tail_observations(value: Any, spec: ResearchSpec) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        if value.get("horizon", value.get("label_horizon", spec.split["label_horizon"])) != spec.split["label_horizon"]:
            raise _EvidenceError("invalid_label_tail", "label_tail_report horizon differs from ResearchSpec")
        value = value.get("observations", value.get("tail", value.get("items")))
    if not isinstance(value, list):
        raise _EvidenceError("missing_label_tail_report", "label_tail_report must contain per-date observations")
    horizon = spec.split["label_horizon"]
    if len(value) != horizon:
        raise _EvidenceError("invalid_label_tail", f"label_tail_report must contain exactly the last {horizon} observed dates")
    observations = []
    previous = None
    for entry in value:
        if not isinstance(entry, Mapping):
            raise _EvidenceError("invalid_label_tail", "Each label tail observation must be an object")
        day = _parse_day(entry.get("date"), "label_tail_report.date")
        rows = entry.get("instrument_rows", entry.get("rows"))
        non_null = entry.get("non_null_labels")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
            raise _EvidenceError("invalid_label_tail", "Each label tail date needs actual instrument_rows > 0")
        if isinstance(non_null, bool) or not isinstance(non_null, int) or non_null != 0:
            raise _EvidenceError("non_null_label_tail", "All labels in the horizon-length future tail must be null")
        if previous is not None and day <= previous:
            raise _EvidenceError("invalid_label_tail", "Label tail dates must be strictly increasing")
        previous = day
        observations.append({"date": _iso(day), "instrument_rows": rows, "non_null_labels": non_null})
    expected_last = _parse_day(spec.split["test"]["end"], "split.test.end")
    if observations[-1]["date"] != _iso(expected_last):
        raise _EvidenceError("invalid_label_tail", "Label tail must end at research.test_end, not an earlier or synthetic date")
    return observations


def _validate_json_artifact_content(reference: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    path = Path(reference["path"])
    if path.suffix.lower() != ".json":
        return
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _EvidenceError("invalid_artifact_content", f"JSON artifact cannot be parsed: {path.name}") from exc
    if not isinstance(content, Mapping):
        return
    keys = ("rows", "feature_columns", "train_range", "test_range", "label_tail_report", "metrics")
    for key in keys:
        if key in content and key in result and content[key] != result[key]:
            raise _EvidenceError("artifact_content_mismatch", f"JSON artifact content disagrees with implementation result for {key}: {path.name}")


def _validation_checks(result: Mapping[str, Any], spec: ResearchSpec, candidate: Mapping[str, Any], references: list[dict[str, Any]], redactions: tuple[str, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def check(code: str, condition: bool, detail: str) -> None:
        checks.append({"code": code, "passed": bool(condition), "detail": detail})
        if not condition:
            errors.append({"code": code, "message": detail})

    rows = result.get("rows")
    check("rows_positive", isinstance(rows, int) and not isinstance(rows, bool) and rows > 0, "rows must be a positive integer from the implementation result")
    features = result.get("feature_columns")
    check("feature_columns_present", isinstance(features, list) and bool(features) and all(isinstance(x, str) and x for x in features), "feature_columns must be a nonempty list of names")
    if isinstance(features, list) and features:
        check("feature_columns_unique", len(set(features)) == len(features), "feature_columns must be unique")
        bad = [name for name in features if not _feature_name_allowed(name)]
        check("feature_columns_allowed", not bad, f"Unavailable or undeclared L2/stale output features: {bad}")
        missing = [name for name in candidate["feature_columns"] if name not in features]
        check("declared_features_materialized", not missing, f"Declared features missing from implementation result: {missing}")
    ranges = result.get("ranges", {}) if isinstance(result.get("ranges", {}), Mapping) else {}
    try:
        train = _parse_result_range(result.get("train_range", result.get("train", ranges.get("train"))), "train_range")
        test = _parse_result_range(result.get("test_range", result.get("test", ranges.get("test"))), "test_range")
        expected_train = spec.split["train"]
        expected_validation = spec.split["validation"]
        expected_test = spec.split["test"]
        check("train_range_contract", _iso(train[0]) >= expected_train["start"] and _iso(train[1]) <= expected_train["end"], "train_range must stay inside the shared train split")
        check("test_range_contract", _iso(test[0]) >= expected_test["start"] and _iso(test[1]) <= expected_test["end"], "test_range must stay inside the shared test split")
        check("train_test_disjoint", train[1] < _parse_day(expected_validation["start"], "validation.start") and test[0] > _parse_day(expected_validation["end"], "validation.end"), "train/test ranges may not leak into each other or validation")
    except _EvidenceError as exc:
        check(exc.code, False, exc.message)
        train = test = None
    if "validation_range" in result or "validation" in result or "validation" in ranges:
        try:
            validation = _parse_result_range(result.get("validation_range", result.get("validation", ranges.get("validation"))), "validation_range")
            check("validation_range_contract", _iso(validation[0]) >= expected_validation["start"] and _iso(validation[1]) <= expected_validation["end"], "validation_range must stay inside the shared validation split")
        except _EvidenceError as exc:
            check(exc.code, False, exc.message)
    tail = _tail_observations(result.get("label_tail_report"), spec)
    metrics = result.get("metrics")
    _metrics_diagnostics(metrics)
    if isinstance(metrics, Mapping) and isinstance(rows, int):
        if "rows" in metrics:
            check("metric_rows_consistent", metrics["rows"] == rows, "metrics.rows must equal implementation rows")
        partition_rows = [metrics.get(key) for key in ("train_rows", "validation_rows", "test_rows")]
        if all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in partition_rows):
            check("partition_rows_consistent", sum(partition_rows) <= rows, "train/validation/test diagnostic rows may not exceed total rows")
    coverage = result.get("coverage_report")
    if coverage is not None:
        if not isinstance(coverage, Mapping):
            check("coverage_report_valid", False, "coverage_report must be an object")
        else:
            names = ("day_only", "minute_only", "day_minute")
            counts = [coverage.get(name) for name in names]
            valid_counts = all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in counts)
            check("coverage_report_valid", valid_counts, "coverage_report needs non-negative day_only/minute_only/day_minute counts")
            if valid_counts and isinstance(rows, int):
                check("coverage_rows_consistent", sum(counts) == rows, "coverage category rows must sum to implementation rows")
    for reference in references:
        current = _verify_reference(reference)
        if current["sha256"] != reference["sha256"] or current["bytes"] != reference["bytes"]:
            raise _EvidenceError("artifact_hash_mismatch", f"Artifact changed after Implementation: {reference['path']}")
        _validate_json_artifact_content(reference, result)
    normalized = {
        "rows": rows,
        "feature_columns": features,
        "train_range": _range(*train) if train else None,
        "test_range": _range(*test) if test else None,
        "label_tail_report": tail,
        "metrics": metrics,
        "coverage_report": coverage,
        "artifact_count": len(references),
    }
    return checks, {"values": normalized, "errors": errors, "redactions_used": len(redactions)}


# ---------- Run, failure persistence, and analysis ----------


def _failure(code: str, message: str, stage: str) -> dict[str, str]:
    return {"code": code, "message": message, "stage": stage}


def _failed_stage_base(spec: ResearchSpec | None, stage: str, error: Mapping[str, str]) -> dict[str, Any]:
    if spec is None:
        return {
            "schema_version": RESEARCH_FLOW_SCHEMA_VERSION, "stage": stage, "state": "failed", "completed": False,
            "failure_reasons": [dict(error)], "orders_enabled": False, "external_publish_enabled": False,
        }
    report = _stage_base(spec, stage)
    report["state"] = "failed"
    report["completed"] = False
    report["failure_reasons"] = [dict(error)]
    return report


def _persist_failure(output: Path, spec: ResearchSpec | None, candidate_id: str, current_stage: str, error: Mapping[str, str], stages: Mapping[str, Any], files: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if current_stage in STAGES and not stages.get(current_stage, {}).get("completed"):
        stage_report = _failed_stage_base(spec, current_stage, error)
        if extra:
            stage_report.update(_clone(extra))
        stage_path = output / STAGE_FILENAMES[current_stage]
        _atomic_write_json(stage_path, stage_report)
        files = {**files, current_stage: _source_file(stage_path, f"{current_stage.lower()}_failure")}
    ordered = []
    for stage in STAGES:
        value = stages.get(stage, {"state": "pending", "completed": False})
        ordered.append({"stage": stage, **_clone(value)})
    report = _failed_stage_base(spec, current_stage, error)
    report.update({
        "stage": "ResearchRun",
        "status": "fail",
        "pass": False,
        "candidate_id": candidate_id,
        "stages": ordered,
        "failure_reason": error["message"],
        "failure_reasons": [dict(error)],
        "files": dict(files),
        "analysis_performed": False,
        "auto_selected": False,
        "disclaimer": "Failed evidence validation; no model acceptance, ranking, return claim, recommendation, publication, or order.",
    })
    if extra:
        report.update(_clone(extra))
    _atomic_write_json(output / "failure.json", report)
    return report


def run_candidate(
    specification: ResearchSpec | Mapping[str, Any] | str | Path,
    candidate_id: str,
    implementation_fn: Callable[..., Mapping[str, Any]],
    output_dir: str | Path | None = None,
    *,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run one declared candidate through all five stages and return JSON data.

    Callback contract (named parameters are recommended)::

        implementation_fn(specification: dict, candidate: dict, artifact_dir: Path) -> dict

    The callback must really create at least one nonempty artifact and return
    rows, feature_columns, train_range, test_range, label_tail_report, metrics,
    and artifacts.  Artifact descriptors can include an expected sha256; hashes
    and overlapping JSON result fields are independently checked here.
    """
    if output_dir is not None and out_dir is not None and Path(output_dir) != Path(out_dir):
        raise ValueError("Pass only one of output_dir and out_dir")
    if output_dir is None and out_dir is None:
        raise ValueError("output_dir is required")
    output = Path(output_dir or out_dir).resolve()  # type: ignore[arg-type]
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(candidate_id, Mapping):
        candidate_id = str(candidate_id.get("candidate_id", ""))
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("candidate_id is required")
    spec: ResearchSpec | None = None
    current_stage = "Specification"
    stages: dict[str, Any] = {stage: {"state": "pending", "completed": False} for stage in STAGES}
    files: dict[str, Any] = {}
    result: Mapping[str, Any] = {}
    references: list[dict[str, Any]] = []
    callback_info: dict[str, Any] = {"invoked": False, "exception": None}
    try:
        spec = _coerce_spec(specification)
        candidates = [item for item in spec.candidates if item["candidate_id"] == candidate_id]
        if not candidates:
            raise _EvidenceError("unknown_candidate", f"Only declared candidates may be evaluated: {candidate_id}")
        candidate = candidates[0]
        spec_path = _write_specification_if_needed(spec, output)
        files["Specification"] = _source_file(spec_path, "specification")
        stages["Specification"] = {"state": "completed", "completed": True, "file": files["Specification"]}

        current_stage = "Synthesis"
        synthesis = create_synthesis(spec, output, candidate_id=candidate_id)
        synthesis_path = output / STAGE_FILENAMES["Synthesis"]
        files["Synthesis"] = _source_file(synthesis_path, "synthesis")
        stages["Synthesis"] = {"state": "completed", "completed": True, "file": files["Synthesis"]}

        current_stage = "Implementation"
        artifact_dir = output / "artifacts" / candidate_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        callback_info["invoked"] = True
        try:
            raw_result = _invoke_implementation(implementation_fn, spec, candidate, artifact_dir)
        except Exception as exc:
            message = _scrub_text(f"{type(exc).__name__}: {exc}", spec._redactions)
            callback_info["exception"] = message
            raise _EvidenceError("implementation_callback_failed", f"implementation_fn raised: {message}") from exc
        if not isinstance(raw_result, Mapping):
            raise _EvidenceError("invalid_implementation_result", "implementation_fn must return a result dictionary with evidence")
        result = _sanitize(raw_result, list(spec._redactions))
        result_path = artifact_dir / "implementation_result.json"
        _atomic_write_json(result_path, result)
        references = _result_artifacts(result, artifact_dir)
        result_reference = _source_file(result_path, "implementation_callback_result")
        implementation = _stage_base(spec, "Implementation")
        implementation.update({
            "candidate_id": candidate_id,
            "candidate": _clone(candidate),
            "callback": callback_info,
            "result": _clone(result),
            "artifacts": references,
            "evidence": [files["Synthesis"], result_reference, *references],
            "new_evidence": {"callback_result": result_reference, "artifact_hashes": [item["sha256"] for item in references]},
            "disclaimer": "Callback output and artifacts captured; acceptance still requires Validation.",
        })
        implementation_path = output / STAGE_FILENAMES["Implementation"]
        _atomic_write_json(implementation_path, implementation)
        files["Implementation"] = _source_file(implementation_path, "implementation")
        stages["Implementation"] = {"state": "completed", "completed": True, "file": files["Implementation"]}

        current_stage = "Validation"
        if _verify_reference(files["Implementation"])["sha256"] != files["Implementation"]["sha256"]:
            raise _EvidenceError("implementation_tampered", "Implementation report changed before Validation")
        try:
            checks, validation_values = _validation_checks(result, spec, candidate, references, spec._redactions)
            if validation_values["errors"]:
                first = validation_values["errors"][0]
                raise _EvidenceError(first["code"], first["message"])
        except _EvidenceError:
            raise
        except ValueError as exc:
            code = exc.code if isinstance(exc, _EvidenceError) else "evidence_validation_failed"
            raise _EvidenceError(code, str(exc)) from exc
        checks_path = artifact_dir / "validation_checks.json"
        _atomic_write_json(checks_path, {"candidate_id": candidate_id, "checks": checks, "validated_values": validation_values["values"]})
        checks_reference = _source_file(checks_path, "validation_checks")
        validation = _stage_base(spec, "Validation")
        validation.update({
            "candidate_id": candidate_id,
            "checks": checks,
            "validated_values": validation_values["values"],
            "artifacts_rehashed": references,
            "evidence": [files["Implementation"], checks_reference, *references],
            "new_evidence": {"validation_checks": checks_reference, "all_checks_passed": True},
            "disclaimer": "Structural, temporal, label, diagnostic, and artifact checks passed; no return or strategy conclusion.",
        })
        validation_path = output / STAGE_FILENAMES["Validation"]
        _atomic_write_json(validation_path, validation)
        files["Validation"] = _source_file(validation_path, "validation")
        stages["Validation"] = {"state": "completed", "completed": True, "file": files["Validation"]}

        current_stage = "Analysis"
        if _verify_reference(files["Validation"])["sha256"] != files["Validation"]["sha256"]:
            raise _EvidenceError("validation_tampered", "Validation report changed before Analysis")
        if _verify_reference(checks_reference)["sha256"] != checks_reference["sha256"]:
            raise _EvidenceError("validation_evidence_tampered", "Validation check evidence changed before Analysis")
        diagnostics = {
            "candidate_id": candidate_id,
            "kind": candidate["kind"],
            "shared_split": _clone(spec.split),
            "data_diagnostics": _clone(validation_values["values"]),
            "auto_selected": False,
            "comparison_policy": "Other candidates require their own independently validated run; no best candidate is selected here.",
            "claimer": "Data and implementation diagnostics only. Not a return, ranking, strategy recommendation, live signal, or order.",
        }
        diagnostics_path = artifact_dir / "analysis_diagnostics.json"
        _atomic_write_json(diagnostics_path, diagnostics)
        diagnostics_reference = _source_file(diagnostics_path, "analysis_diagnostics")
        analysis = _stage_base(spec, "Analysis")
        analysis.update({
            "status": "pass",
            "pass": True,
            "candidate_id": candidate_id,
            "diagnostics": diagnostics,
            "evidence": [files["Validation"], diagnostics_reference, checks_reference, *references],
            "new_evidence": {"analysis_diagnostics": diagnostics_reference},
            "auto_selected": False,
            "orders_enabled": False,
            "external_publish_enabled": False,
        })
        analysis_path = output / STAGE_FILENAMES["Analysis"]
        _atomic_write_json(analysis_path, analysis)
        files["Analysis"] = _source_file(analysis_path, "analysis")
        stages["Analysis"] = {"state": "completed", "completed": True, "file": files["Analysis"]}
        run_summary = dict(analysis)
        run_summary.update({
            "stage": "ResearchRun",
            "stages": [{"stage": stage, **_clone(stages[stage])} for stage in STAGES],
            "files": files,
            "analysis_performed": True,
            "failure_reason": None,
        })
        return run_summary
    except Exception as exc:
        error = exc if isinstance(exc, _EvidenceError) else _EvidenceError("research_flow_error", f"{type(exc).__name__}: {exc}")
        safe_message = _scrub_text(error.message, spec._redactions if spec else ())
        failure = _failure(error.code, safe_message, current_stage)
        extra: dict[str, Any] = {"callback": callback_info}
        if result:
            extra["partial_result"] = _sanitize(result, list(spec._redactions) if spec else [])
        if references:
            extra["artifacts"] = references
        return _persist_failure(output, spec, candidate_id, current_stage, failure, stages, files, extra)


__all__ = [
    "ALLOWED_MODELS",
    "CANDIDATE_KINDS",
    "RESEARCH_FLOW_SCHEMA_VERSION",
    "ResearchSpec",
    "STAGES",
    "STAGE_FILENAMES",
    "create_specification",
    "create_synthesis",
    "run_candidate",
]
