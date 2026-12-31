"""Integrated ETF data/provider and reproducible research workflow.

All writes stay in explicit ETF dataset/report directories. This orchestrator
does not decorate another platform or create live orders.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .baseline import fit_candidate
from .etf_pipeline import _symbol as canonical_etf_symbol, stage_etf_snapshot
from .features import build_day_features, build_feature_panel, build_minute_features
from .research_flow import create_specification, run_candidate
from ..client import FtShareClient, day_str
from ..io import atomic_json, scan_secret, sha256
from ..normalize import calendar_table, day_str, normalize_symbol, raw_record
from ..pipeline import dump_qlib
from ..verify import official_health, readback


DAY_FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "intraday", "amplitude", "volatility20", "downside20", "drawdown60", "amount_log"]
MINUTE_FEATURES = ["minute_intraday_return", "minute_realized_volatility", "minute_downside_volatility", "minute_max_drawdown", "minute_last_bar_return", "minute_close_vwap_deviation", "minute_pm_am_return_difference", "minute_amount_hhi", "minute_amount_cv", "minute_amplitude", "minute_close_location", "minute_up_bar_ratio"]


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def prepare_qlib_inputs(staging: Path, staging_manifest: dict[str, Any], calendar: list[pd.Timestamp], output: Path) -> tuple[Path, dict[str, Any]]:
    """Adapt nested daily/*.parquet into the stock-compatible flat dump input."""
    source = staging.resolve()
    out = output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for item in staging_manifest["files"]:
        if "symbol" not in item:
            continue
        source_path = (source / item["file"]).resolve()
        if not source_path.is_relative_to(source) or not source_path.is_file():
            raise ValueError(f"Unsafe/missing ETF artifact: {source_path}")
        symbol = canonical_etf_symbol(item["symbol"])
        frame = pd.read_parquet(source_path, columns=["symbol", "date"])
        if len(frame) != int(item["rows"]) or frame["symbol"].nunique() != 1 or str(frame["symbol"].iloc[0]) != symbol or frame["date"].duplicated().any():
            raise ValueError(f"ETF one-fileone-symbol contract failed: {symbol}")
        target = out / f"{symbol.lower()}.parquet"
        expected_hash = sha256(source_path)
        recorded_hash = item.get("sha256")
        if recorded_hash is not None and str(recorded_hash).lower() != expected_hash:
            raise ValueError(f"ETF manifest hash differs from the source artifact: {symbol}")
        if not target.exists() or sha256(target) != expected_hash:
            temp = out / (target.name + ".tmp")
            shutil.copyfile(source_path, temp)
            temp.replace(target)
        if sha256(target) != expected_hash:
            raise ValueError(f"ETF provider-copy hash differs: {symbol}")
        files.append({"symbol": symbol, "file": target.name, "rows": len(frame), "sha256": expected_hash})
    if {row["symbol"] for row in files} != set(staging_manifest["universe"]):
        raise ValueError("Daily files do not completely cover the declared universe")
    dates = sorted(pd.Timestamp(x) for x in calendar)
    if not dates or len(set(dates)) != len(dates):
        raise ValueError("Exchange calendar is absent or duplicated")
    result = {**staging_manifest, "calendar": {"days": len(dates), "first": str(dates[0].date()), "last": str(dates[-1].date()), "dates": [str(x.date()) for x in dates], "source": "ft_v1_time_trading_calendar"}, "files": files}
    atomic_json(out / "manifest.json", result)
    return out, result


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is pd.NA:
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _load_daily(staging: Path, universe: list[str]) -> dict[str, pd.DataFrame]:
    result = {}
    for symbol in universe:
        path = staging / "daily" / (symbol.lower() + ".parquet")
        frame = pd.read_parquet(path)
        if frame["date"].duplicated().any() or str(frame["symbol"].iloc[0]) != symbol:
            raise ValueError(f"Invalid serialized ETF frame: {symbol}")
        result[symbol] = frame
    return result


def _minute_input(staging: Path) -> pd.DataFrame:
    frame = pd.read_parquet(staging / "minutes.parquet")
    if frame.empty:
        return frame
    if "source_open_ts_ms" in frame.columns and "ts_millis_open" not in frame.columns:
        frame["ts_millis_open"] = frame["source_open_ts_ms"]
    if "interval" not in frame.columns:
        raise ValueError("Missing explicit minute interval")
    values = pd.to_numeric(frame["interval"], errors="raise")
    if not values.eq(60).all():
        raise ValueError("Only interval=60 is supported without resampling other source frequencies")
    return frame


def _feature_artifacts(staging: Path, manifest: dict[str, Any], reports: Path) -> dict[str, Any]:
    daily = _load_daily(staging, manifest["universe"])
    nav = pd.read_parquet(staging / "nav_share.parquet")
    minute = _minute_input(staging)
    day = build_day_features(daily, nav)
    ms = build_minute_features(minute)
    panel = build_feature_panel(day, ms, horizon=5)
    target = reports / "features"
    target.mkdir(parents=True, exist_ok=True)
    for name, frame in [("day_features", day), ("minute_features", ms), ("panel", panel)]:
        frame.to_parquet(target / f"{name}.parquet", compression="zstd", index=True)
    required = ["symbol", "trade_code", "nav_date", "publish_date", "unit_nav"]
    present = {name: sorted(name for name in nav.columns if name in required) for name in required}
    metadata = {"day": _safe_json(day.attrs), "minute": _safe_json(ms.attrs), "panel": _safe_json(panel.attrs), "nav_columns": list(nav.columns), "presence": present,
                "paths": {name: str(target / f"{name}.parquet") for name in ["day_features", "minute_features", "panel"]}}
    atomic_json(target / "metadata.json", metadata)
    atomic_json(reports / "feature_summary.json", {
        "day_rows": len(day), "minute_rows": len(ms), "panel_rows": len(panel),
        "day_feature_shape": list(day.shape), "minute_feature_shape": list(ms.shape),
        "coverage": _safe_json(panel.attrs.get("quality", {})), "label": panel.attrs.get("label_policy", {}),
        "nav_unpublished_fields_are_not_imputed": True, "l2_fields_used": False,
                "source_as_of": manifest.get("source_as_of"),
        "no_order_or_external_signal": True,
    })
    return {"day": day, "minute": ms, "panel": panel, "directory": target}


def _model_config(config: dict[str, Any]) -> dict[str, Any]:
    source = config["research"]
    return {**source, "label_horizon": int(source.get("label_horizon", 5)), "label_column": "return_5"}


def _experiment_namespace(config: dict[str, Any], manifest: dict[str, Any]) -> dict[str, str]:
    """Bind a validated model/evaluation to a reproducible immutable namespace."""
    explicit = (config.get("research") or {}).get("run_id")
    if explicit is not None and (not isinstance(explicit, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", explicit)):
        raise ValueError("research.run_id must contain only ASCII letters, digits, '_' or '-'")
    params = config.get("research") or {}
    execution = config.get("execution") or {}
    identity = {
        "universe": sorted(manifest["universe"]),
        "start_date": config["start_date"], "end_date": config["end_date"],
        "artifacts": sorted(({"file": item["file"], "rows": item["rows"], "sha256": item["sha256"]} for item in manifest["files"]), key=lambda item: item["file"]),
        "minute": config.get("minute") or {},
        "split_and_model": {key: params.get(key) for key in ("train_end", "validation_end", "test_end", "label_horizon", "seed", "rebalance", "top_k", "commission_bps", "slippage_bps", "notional_cny", "max_trade_fraction", "num_boost_round")},
        "execution": {"mode": execution.get("mode", "continuous"), "lot_size": execution.get("lot_size", 100)},
    }
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    return {"namespace": explicit or f"v_{digest[:20]}", "data_execution_fingerprint": digest}


def _implementation(panel: pd.DataFrame, feature_columns: list[str], config: dict[str, Any], spec: dict[str, Any], candidate: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    name = candidate["candidate_id"]
    out = artifact_dir / name
    fields = list(dict.fromkeys(feature_columns))
    subset = panel.loc[:, fields + ["return_5"]]
    result = fit_candidate(subset, config, out)
    source_row_count = int(len(subset))
    dates = subset.index.get_level_values("datetime")
    valid_label = subset["return_5"].notna().to_numpy()
    train_end, validation_end = pd.Timestamp(config["train_end"]), pd.Timestamp(config["validation_end"])
    usable = valid_label & subset[fields].notna().all(axis=1).to_numpy()
    tr_dates = dates[usable & (dates <= train_end)]
    te_dates = dates[usable & (dates > validation_end)]
    if tr_dates.empty or te_dates.empty:
        raise ValueError("Actual nonempty time ranges are missing for the candidate")
    result["feature_columns"] = fields
    result["train_range"] = {"start": str(tr_dates.min().date()), "end": str(tr_dates.max().date())}
    result["test_range"] = {"start": str(te_dates.min().date()), "end": str(te_dates.max().date())}
    result["label_tail_report"] = [{"date": row["date"], "instrument_rows": row["rows"], "non_null_labels": row["non_null_labels"]} for row in result["label_tail_report"]]
    result["model_fit_rows"] = result["rows"]
    result["rows"] = source_row_count
    if not panel.index.equals(subset.index) or not panel["return_5"].equals(subset["return_5"]):
        raise ValueError("Feature selection changed the panel alignment")
    # Coverage markers are metadata, not model inputs: compute them before the
    # intentional feature-only column selection rather than dropping them.
    result["coverage_report"] = {name: int(panel[name].sum()) for name in ["day_only", "minute_only", "day_minute"]}
    if sum(result["coverage_report"].values()) != source_row_count:
        raise AssertionError("Coverage categories do not sum to the real panel rows")
    result["metrics"]["rows"] = source_row_count
    result["metrics"]["fit_rows"] = result["model_fit_rows"]
    output = out / "high_level_implementation.json"
    atomic_json(output, result)
    result["artifacts"] = [{"path": str(output), "role": "research_model_evidence"}, {"path": str(out / "lightgbm_model.txt"), "role": "lightgbm_model"}]
    return result


def run_etf(config: dict[str, Any], root: Path, *, fetch_data: bool = False, refresh: bool = False, implement_research: bool = True) -> dict[str, Any]:
    if config.get("asset_type") != "etf":
        raise ValueError("This workflow is for the explicit ETF dataset only")
    if (config.get("universe_history") or {}).get("enabled", False):
        raise ValueError("Historical/PIT input is not yet wired into the ETF run; do not reinterpret a static demo as a point-in-time universe")
    if config["research"].get("orders_enabled", False) or config["research"].get("external_publish_enabled", False):
        raise ValueError("Only offline research is authorized")
    root = root.resolve()
    paths = config.get("paths") or {}
    raw = _resolve(root, paths.get("raw_dir", "etf_raw"))
    staging = _resolve(root, paths.get("staging_dir", "etf_staging"))
    provider = _resolve(root, paths.get("provider_dir", "etf_provider"))
    reports = _resolve(root, paths.get("report_dir", "etf_reports"))
    qlib_inputs = _resolve(root, paths.get("qlib_inputs_dir", "etf_qlib_inputs"))
    build_work = _resolve(root, paths.get("build_work_dir", "etf_build_work"))
    execution = config.get("execution") or {}
    execution_mode = execution.get("mode", "continuous")
    lot_size = execution.get("lot_size", 100)
    if execution_mode not in {"continuous", "discrete_lot_v1"}:
        raise ValueError("Execution mode must be continuous or discrete_lot_v1")
    if isinstance(lot_size, bool):
        raise ValueError("Execution lot_size cannot be boolean")
    universe = [canonical_etf_symbol(s) for s in config["universe"]]
    if len(set(universe)) != len(universe):
        raise ValueError("Universe contains duplicate symbols")
    start, end = day_str(config["start_date"]), day_str(config["end_date"])
    minute = config.get("minute", {})
    events = []
    endpoint = config.get("base_url") or config.get("endpoint")
    if fetch_data:
        client_kwargs = {"workers": int(config.get("workers", 2)), "timeout": 45}
        if endpoint:
            client_kwargs["endpoint"] = str(endpoint)
        client = FtShareClient(raw, **client_kwargs)
        response = client.gather_etf(universe, start, end, minute_start=minute["start_date"], minute_end=minute["end_date"], refresh=refresh)
        events = response["events"]
        atomic_json(reports / "fetch_events.json", {"asset_type": "etf", "universe_kind": config.get("universe_kind"), "events": events})
    staged = stage_etf_snapshot(raw, staging, universe, start, end)
    manifest = staged["manifest"]
    identity = _experiment_namespace(config, manifest)
    calendar_wrapper = raw_record(raw, "calendar", "ft_v1_time_trading_calendar", {"market": "cn", "start_date": int(start), "end_date": int(end)})
    calendar = calendar_table(calendar_wrapper)
    export, qlib_manifest = prepare_qlib_inputs(staging, manifest, calendar, qlib_inputs)
    price_limits = None
    execution_evidence = {"mode": execution_mode}
    if execution_mode == "discrete_lot_v1":
        from .execution_inputs import load_execution_limits
        price_limits, execution_meta = load_execution_limits(universe, start, end, raw, required_days=calendar, allow_network=fetch_data, refresh=refresh, endpoint=str(endpoint) if endpoint else None)
        execution_evidence.update({"source_tool": "ft_v1_stk_limit", "band_rows": len(price_limits), "frame_sha256": execution_meta["frame_sha256"], "lot_size": lot_size, "not_a_real_execution_or_shareholder_ledger": True})
    dump = dump_qlib(export, provider, build_work, workers=int(config.get("workers", 2)))
    atomic_json(reports / "dump.json", dump)
    back = readback(export, provider, reports)
    atomic_json(reports / "readback_summary.json", back)
    health = official_health(provider, reports)
    features = _feature_artifacts(staging, manifest, reports)
    panel = features["panel"]
    result: dict[str, Any] = {"status": "provider_verified", "provider": str(provider), "symbols": len(universe), "days": len(calendar), "readback": back["status"], "health": health["outcome"]}
    if implement_research:
        research = _research(panel, config, manifest, export, reports, price_limits=price_limits, identity=identity)
        research["execution_evidence"] = {**execution_evidence, **identity}
        result["research"] = research
        result["status"] = research["status"]
    from ..experiment import alpha158_smoke
    result["alpha158"] = alpha158_smoke(provider, reports)
    key = os.environ.get("FTSHARE_API_KEY", "")
    hits = scan_secret(raw, key) + scan_secret(staging, key) + scan_secret(provider, key) + scan_secret(reports, key)
    if hits:
        raise RuntimeError("Secret was detected in the ETF data/report tree; bundle refused")
    atomic_json(reports / "run_summary.json", result)
    return result


def _research(panel: pd.DataFrame, config: dict[str, Any], manifest: dict[str, Any], export: Path, reports: Path, *, price_limits: pd.DataFrame | None = None, identity: dict[str, str] | None = None) -> dict[str, Any]:
    params = config["research"]
    horizon = int(params.get("label_horizon", 5))
    if horizon != 5:
        raise ValueError("This reproducible candidate config requires the explicitly validated horizon=5")
    missing_day = [col for col in DAY_FEATURES if col not in panel.columns]
    missing_minute = [col for col in MINUTE_FEATURES if col not in panel.columns]
    if missing_day or missing_minute:
        raise ValueError(f"Missing actual feature columns: day={missing_day}, minute={missing_minute}")
    day = DAY_FEATURES.copy()
    if "price_nav_premium" in panel.columns and panel["price_nav_premium"].notna().sum() >= 20:
        day.append("price_nav_premium")
    minute = MINUTE_FEATURES.copy()
    candidates = [
        {"candidate_id": "day", "kind": "day", "model": "lightgbm", "feature_columns": day},
        {"candidate_id": "minute", "kind": "minute", "model": "lightgbm", "feature_columns": minute},
        {"candidate_id": "day_minute", "kind": "day_minute", "model": "lightgbm", "feature_columns": day + minute},
    ]
    spec_config = {
        "schema_version": "ftshare-research-1.0", "start_date": config["start_date"], "end_date": config["end_date"],
        "universe": config["universe"], "universe_kind": "explicit_static_demo_not_pit",
        "dataset_dir": str(export), "minute": {"start": config["minute"]["start_date"], "end": config["minute"]["end_date"]},
        "research": {"train_end": params["train_end"], "validation_end": params["validation_end"], "test_end": params["test_end"], "label_horizon": horizon},
        "candidates": candidates, "seed": params["seed"], "top_k": params["top_k"],
        "commission": params["commission_bps"] / 10000,
        "slippage_bps": params["slippage_bps"], "rebalance": params["rebalance"], "label_column": "return_5",
        "orders_enabled": False, "external_publish_enabled": False,
        "execution_proxy": (config.get("execution") or {}).get("mode", "continuous"),
    }
    identity = identity or _experiment_namespace(config, manifest)
    campaign = reports / "campaign" / identity["namespace"]
    spec_config["experiment_id"] = identity["namespace"]
    spec = create_specification(spec_config, campaign)
    outcomes = []
    for candidate in candidates:
        def implementation(specification: dict, declaration: dict, artifact_dir: Path, current=candidate):
            return _implementation(panel, declaration["feature_columns"], _model_config(config), specification, declaration, artifact_dir)
        outcome = run_candidate(spec, candidate["candidate_id"], implementation, campaign / candidate["candidate_id"])
        if not outcome.get("pass", False):
            raise RuntimeError(f"Research candidate failed validation: {candidate['candidate_id']}; see campaign/failure.json")
        from .evaluation import consume_replay
        model_result = campaign / candidate["candidate_id"] / "artifacts" / candidate["candidate_id"] / candidate["candidate_id"] / "high_level_implementation.json"
        replay_settings = {
            "frequency": params["rebalance"],
            "top_k": int(params["top_k"]),
            "commission_bps": float(params["commission_bps"]),
            "slippage_bps": float(params["slippage_bps"]),
            "notional": float(params["notional_cny"]),
            "max_trade_fraction": float(params["max_trade_fraction"]),
            "mode": (config.get("execution") or {}).get("mode", "continuous"),
            "lot_size": (config.get("execution") or {}).get("lot_size", 100),
        }
        replay = consume_replay(panel, model_result, replay_settings, reports / "replay", price_limits=price_limits)
        outcomes.append({"candidate_id": candidate["candidate_id"], "status": outcome.get("status"), "stage": outcome.get("stage"), "files": outcome.get("files", {}), "replay": replay})
    result = {"status": "complete", "candidates": outcomes, "campaign": str(campaign), "usage_boundary": "Research data/model diagnostics only. No order, future signal, production backtest, upstream integration or return claim."}
    atomic_json(reports / "research_summary.json", result)
    return result
