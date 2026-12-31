"""Validated replay consumption, idempotent reuse, and artifact hash checks."""
from pathlib import Path
import json

import lightgbm as lgb
import pandas as pd
import pytest

from ftshare_qlib.io import sha256
from ftshare_qlib.expansion.evaluation import consume_replay


def fixture(tmp_path: Path):
    days = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29"])
    index = pd.MultiIndex.from_product([["SH510300", "SZ159915"], days], names=["instrument", "datetime"])
    panel = pd.DataFrame({
        "feat": [float(i + 1) for i in range(len(index))],
        "close": [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0] * 2,
        "turnover": [10000000.0] * len(index),
    }, index=index)
    booster = lgb.train({"objective": "regression", "num_threads": 2, "min_data_in_leaf": 1, "verbosity": -1}, lgb.Dataset(panel[["feat"]], label=panel["feat"] * 0.001), num_boost_round=2)
    candidate = tmp_path / "campaign" / "fixture_day"
    artifact_dir = candidate / "artifacts" / "fixture_day" / "fixture_day"
    artifact_dir.mkdir(parents=True)
    model_file = artifact_dir / "lightgbm_model.txt"
    booster.save_model(str(model_file))
    result_file = artifact_dir / "high_level_implementation.json"
    result_file.write_text(json.dumps({"feature_columns": ["feat"], "split": {"validation_end": days[0].isoformat()}, "actual_model": {"artifact": str(model_file)}}), encoding="utf-8")
    evidence = [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in (result_file, model_file)]
    (candidate / "05_analysis.json").write_text(json.dumps({"candidate_id": "fixture_day", "pass": True, "status": "pass", "evidence": evidence}), encoding="utf-8")
    settings = {"frequency": "W-FRI", "top_k": 1, "commission_bps": 3.0, "slippage_bps": 5.0, "notional": 1000.0, "max_trade_fraction": 0.1}
    return panel, result_file, model_file, settings


def test_replay_uses_verified_model_and_reuses_only_complete_hash_cache(tmp_path):
    panel, result, model, settings = fixture(tmp_path)
    first = consume_replay(panel, result, settings, tmp_path / "replay")
    assert first["candidate"]["capacity_state"] == "evaluated"
    assert first["candidate"]["completed_execution_intervals"] == 2
    root = tmp_path / "replay" / "fixture_day" / first["input_fingerprint"][:20]
    assert len([p for p in root.rglob("*") if p.is_file()]) == 5
    assert consume_replay(panel, result, settings, tmp_path / "replay") == first
    model.write_text("tampered booster", encoding="utf-8")
    with pytest.raises(ValueError, match="booster artifact"):
        consume_replay(panel, result, settings, tmp_path / "replay")


def test_replay_refuses_incomplete_or_unowned_cached_files(tmp_path):
    panel, result, _, settings = fixture(tmp_path)
    first = consume_replay(panel, result, settings, tmp_path / "replay")
    root = tmp_path / "replay" / "fixture_day" / first["input_fingerprint"][:20]
    (root / "unexpected.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unowned"):
        consume_replay(panel, result, settings, tmp_path / "replay")
