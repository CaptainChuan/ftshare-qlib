"""Hash-gated model consumption and content-addressed historical replay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .replay import score_from_saved_model, simulate_rebalance
from ..io import atomic_json, sha256


def _limit_identity(price_limits: pd.DataFrame | None) -> str | None:
    if price_limits is None:
        return None
    if not isinstance(price_limits.index, pd.MultiIndex) or list(price_limits.index.names) != ["instrument", "datetime"] or price_limits.index.has_duplicates:
        raise ValueError("Price-limit inputs need unique instrument/datetime keys")
    values = pd.util.hash_pandas_object(price_limits, index=True)
    return hashlib.sha256(values.to_numpy().tobytes() + json.dumps(list(price_limits.columns)).encode("utf-8")).hexdigest()


def _fingerprint(panel: pd.DataFrame, settings: dict[str, Any], booster: Path, result_path: Path, limits_hash: str | None = None) -> str:
    numeric_and_metadata_hash = pd.util.hash_pandas_object(panel, index=True)
    payload = {
        "panel_rows_hash": hashlib.sha256(numeric_and_metadata_hash.to_numpy().tobytes()).hexdigest(),
        "panel_columns": list(panel.columns),
        "booster_sha256": sha256(booster),
        "implementation_sha256": sha256(result_path),
        # Cache identity includes the actual scoring/replay implementation, not
        # just data. A bug fix or model-reading change must not reuse old results.
        "replay_logic_sha256": sha256(Path(__file__).with_name("replay.py")),
        "evaluation_logic_sha256": sha256(Path(__file__)),
        "execution_input_logic_sha256": sha256(Path(__file__).with_name("discrete_replay.py")),
        "execution_input_contract_sha256": sha256(Path(__file__).with_name("execution_inputs.py")),
        "price_limits_hash": limits_hash,
        "settings": settings,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reuse_validated(directory: Path, candidate_id: str, fingerprint: str) -> dict[str, Any] | None:
    summary_path = directory / "comparison_summary.json"
    if not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("input_fingerprint") != fingerprint or summary.get("candidate_id") != candidate_id:
        raise ValueError("Replay cache identity differs from the actual model/panel/settings")
    required = {
        "candidate/rebalance_summary.json",
        "candidate/rebalance_curve.csv",
        "equal_weight_reference/rebalance_summary.json",
        "equal_weight_reference/rebalance_curve.csv",
        "comparison_summary.json",
    }
    recorded = summary.get("artifact_hashes")
    if not isinstance(recorded, dict) or set(recorded) != required - {"comparison_summary.json"}:
        raise ValueError("Replay cache lacks a complete four-artifact manifest")
    present = {str(path.relative_to(directory)).replace("\\", "/") for path in directory.rglob("*") if path.is_file()}
    if present != required:
        raise ValueError("Replay cache is incomplete or contains unowned artifacts")
    for relative, expected in recorded.items():
        if sha256(directory / relative) != expected:
            raise ValueError(f"Replay cache failed its stored hash: {relative}")
    if json.loads((directory / "candidate/rebalance_summary.json").read_text(encoding="utf-8")) != summary["candidate"]:
        raise ValueError("Replay candidate summary differs from the comparison manifest")
    if json.loads((directory / "equal_weight_reference/rebalance_summary.json").read_text(encoding="utf-8")) != summary["equal_weight_reference"]:
        raise ValueError("Replay equal-weight summary differs from the comparison manifest")
    return summary


def consume_replay(panel: pd.DataFrame, candidate_result_file: Path, settings: dict[str, Any], output: Path, *, price_limits: pd.DataFrame | None = None) -> dict[str, Any]:
    """Consume only verified artifacts; make deterministic runs safely repeatable."""
    result_path = Path(candidate_result_file).resolve()
    # <campaign>/<candidate>/artifacts/<candidate>/<candidate>/high_level.json
    campaign = result_path.parents[3]
    candidate_id = result_path.parent.name
    analysis = json.loads((campaign / "05_analysis.json").read_text(encoding="utf-8"))
    if analysis.get("candidate_id") != candidate_id or analysis.get("pass") is not True or analysis.get("status") != "pass":
        raise ValueError("Only a candidate that passed all five validation stages may enter replay")

    def checked_evidence(path: Path, description: str) -> None:
        matching = [item for item in analysis.get("evidence", []) if Path(item.get("path", "")).resolve() == path.resolve()]
        if len(matching) != 1 or sha256(path) != matching[0].get("sha256") or path.stat().st_size != matching[0].get("bytes"):
            raise ValueError(f"Replay input has no matching verified {description} hash")

    checked_evidence(result_path, "implementation artifact")
    high_level = json.loads(result_path.read_text(encoding="utf-8"))
    booster = Path(high_level["actual_model"]["artifact"])
    checked_evidence(booster, "booster artifact")
    execution_mode = settings.get("mode", "continuous")
    if execution_mode not in {"continuous", "discrete_lot_v1"}:
        raise ValueError("Execution mode must be continuous or discrete_lot_v1")
    if execution_mode == "discrete_lot_v1" and price_limits is None:
        raise ValueError("Discrete execution requires actual source price bands")
    if execution_mode == "continuous" and price_limits is not None:
        raise ValueError("Do not silently enable execution constraints in continuous mode")
    limits_hash = _limit_identity(price_limits)
    fingerprint = _fingerprint(panel, settings, booster, result_path, limits_hash)
    directory = output.resolve() / candidate_id / fingerprint[:20]
    if directory.is_file():
        raise ValueError("Replay cache path is not a directory")
    if directory.exists():
        cached = _reuse_validated(directory, candidate_id, fingerprint)
        if cached is None:
            raise ValueError("A partial replay output cannot be treated as completed evidence")
        return cached

    scores = score_from_saved_model(booster, panel, high_level["feature_columns"], high_level["split"]["validation_end"])
    if scores.empty:
        raise ValueError("No holdout score rows are available for the replay")
    close = panel["close"].unstack("instrument").sort_index()
    money = panel["turnover"].unstack("instrument").sort_index()
    raw_close = panel["raw_close"].unstack("instrument").sort_index() if execution_mode == "discrete_lot_v1" else None
    for frame, name in [(close, "prices"), (money, "money")]:
        if frame.index.duplicated().any():
            raise ValueError(f"Replay {name} calendar contains duplicate sessions")

    def run(directory: Path, selector=None):
        if execution_mode == "discrete_lot_v1":
            from .discrete_replay import simulate_discrete_rebalance
            return simulate_discrete_rebalance(close, raw_close, scores, price_limits, frequency=settings["frequency"], top_k=settings["top_k"], commission_bps=settings["commission_bps"], slippage_bps=settings["slippage_bps"], pick_weights=selector, notional=settings.get("notional", 1000000.0), turnover=money, max_trade_fraction=settings.get("max_trade_fraction"), lot_size=settings.get("lot_size", 100), output_dir=directory)
        return simulate_rebalance(close, scores, frequency=settings["frequency"], top_k=settings["top_k"], commission_bps=settings["commission_bps"], slippage_bps=settings["slippage_bps"], pick_weights=selector, notional=settings.get("notional"), turnover=money, max_trade_fraction=settings.get("max_trade_fraction"), output_dir=directory)

    evaluated = run(directory / "candidate")
    equal_indices = close.columns

    def equal_weight(_):
        return pd.Series(1.0 / len(equal_indices), index=equal_indices)

    reference = run(directory / "equal_weight_reference", equal_weight)
    artifact_hashes = {}
    for relative in ["candidate/rebalance_summary.json", "candidate/rebalance_curve.csv", "equal_weight_reference/rebalance_summary.json", "equal_weight_reference/rebalance_curve.csv"]:
        artifact_hashes[relative] = sha256(directory / relative)
    summary = {
        "schema_version": "ftshare-replay-1.0", "candidate_id": candidate_id,
        "frequency": settings["frequency"], "top_k": settings["top_k"],
        "booster_sha256": sha256(booster), "implementation_hash": sha256(result_path),
        "input_fingerprint": fingerprint, "artifact_hashes": artifact_hashes,
        "execution_mode": execution_mode, "price_limits_hash": limits_hash,
        "score_rows": len(scores), "score_start": str(scores.index.get_level_values("datetime").min().date()),
        "score_end": str(scores.index.get_level_values("datetime").max().date()),
        "candidate": evaluated["summary"], "equal_weight_reference": reference["summary"],
        "price_basis": "Qlib-adjusted next-session-close proxy, not real execution price or NAV",
        "static_demo_universe_not_pit": True,
        "notional_is_not_account_capital": True,
        "lot_rounding_modeled": execution_mode == "discrete_lot_v1",
        "fill_guarantee_not_modeled": True,
        "no_best_candidate_selected": True,
        "no_order_or_live_signal": True,
    }
    atomic_json(directory / "comparison_summary.json", summary)
    if _reuse_validated(directory, candidate_id, fingerprint) != summary:
        raise RuntimeError("Persisted replay evidence did not round-trip its hashes")
    return summary
