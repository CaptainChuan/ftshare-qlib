"""ETF provider-copy integrity and command-routing tests (all offline)."""
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from ftshare_qlib.cli import main
from ftshare_qlib.expansion.etf_pipeline import _symbol
from ftshare_qlib.expansion.etf_runtime import prepare_qlib_inputs
from ftshare_qlib.expansion.etf_pipeline import _calendar
from ftshare_qlib.io import sha256
import json


def _fixture_file(root: Path):
    stem = root / "daily/sh510300.parquet"
    stem.parent.mkdir(parents=True)
    frame = pd.DataFrame({"symbol": ["SH510300", "SH510300"], "date": [pd.Timestamp("2025-12-30"), pd.Timestamp("2025-12-31")], "close": [1.0, 1.01], "factor": [0.1, 0.1], "raw_close": [10.0, 10.1]})
    frame.to_parquet(stem, index=False)
    manifest = {"asset_type": "etf", "universe": ["SH510300"], "files": [{"symbol": "SH510300", "file": "daily/sh510300.parquet", "rows": 2, "sha256": sha256(stem)}, {"file": "nav_share.parquet", "rows": 0}]}
    return stem, manifest


def test_etfsymbol_is_idempotent_for_all_supported_aliases():
    assert _symbol("510300.SH") == "SH510300"
    assert _symbol("SH510300") == "SH510300"
    assert _symbol("510300.XSHG") == "SH510300"
    with pytest.raises(ValueError):
        _symbol("510300.OF")


def test_history_flag_cannot_turn_static_demo_into_pit(tmp_path):
    from ftshare_qlib.expansion.etf_runtime import run_etf
    config = {"asset_type": "etf", "research": {}, "universe_history": {"enabled": True}}
    with pytest.raises(ValueError, match="Historical/PIT input"):
        run_etf(config, tmp_path)


def test_enhancement_fetch_uses_separate_raw_and_staging_directories(tmp_path):
    from ftshare_qlib.expansion.etf_runtime import run_etf
    config = {
        "asset_type": "etf", "universe": ["510300.SH"], "universe_kind": "explicit_static_demo_not_pit",
        "start_date": "20251230", "end_date": "20261230", "minute": {"start_date": "20251230", "end_date": "20261230"},
        "universe_history": {"enabled": False},
        "research": {"orders_enabled": False, "external_publish_enabled": False},
        "paths": {"raw_dir": "enhancement/raw", "staging_dir": "enhancement/staging", "qlib_inputs_dir": "enhancement/qlib", "provider_dir": "enhancement/provider", "build_work_dir": "enhancement/build", "report_dir": "enhancement/reports"},
    }
    with mock.patch("ftshare_qlib.expansion.etf_runtime.FtShareClient") as sdk_class, mock.patch("ftshare_qlib.expansion.etf_runtime.stage_etf_snapshot", side_effect=RuntimeError("stop-before-dump")) as staged:
        sdk_class.return_value.gather_etf.return_value = {"events": []}
        with pytest.raises(RuntimeError, match="stop-before-dump"):
            run_etf(config, tmp_path, fetch_data=True)
    args, _ = staged.call_args
    assert args[0] == (tmp_path / "enhancement/raw").resolve()
    assert args[1] == (tmp_path / "enhancement/staging").resolve()
    sdk_class.assert_called_once_with((tmp_path / "enhancement/raw").resolve(), workers=2, timeout=45)


def test_run_namespace_is_reproducible_but_separates_new_semantics_and_data():
    from ftshare_qlib.expansion.etf_runtime import _experiment_namespace
    config = {
        "start_date": "20251230", "end_date": "20261230", "minute": {"start_date": "20251230", "end_date": "20261230"},
        "research": {"train_end": "20261030", "validation_end": "20261130", "test_end": "20261230", "top_k": 3},
        "execution": {"mode": "discrete_lot_v1", "lot_size": 100},
    }
    manifest = {"universe": ["SH510300"], "files": [{"file": "daily/sh510300.parquet", "rows": 243, "sha256": "a" * 64}]}
    first = _experiment_namespace(config, manifest)
    assert first == _experiment_namespace(config, manifest)
    assert first["namespace"].startswith("v_")
    assert _experiment_namespace({**config, "execution": {"mode": "discrete_lot_v1", "lot_size": 10}}, manifest)["namespace"] != first["namespace"]
    changed_data = {"universe": manifest["universe"], "files": [{"file": "daily/sh510300.parquet", "rows": 243, "sha256": "b" * 64}]}
    assert _experiment_namespace(config, changed_data)["namespace"] != first["namespace"]
    assert _experiment_namespace({**config, "research": {**config["research"], "run_id": "explicit_annual_v1"}}, manifest)["namespace"] == "explicit_annual_v1"
    with pytest.raises(ValueError, match="run_id"):
        _experiment_namespace({**config, "research": {**config["research"], "run_id": "../other"}}, manifest)


def test_flat_provider_copy_preserves_hash_and_calendar(tmp_path):
    staging = tmp_path / "staging"
    source, manifest = _fixture_file(staging)
    export, result = prepare_qlib_inputs(staging, manifest, [pd.Timestamp("2025-12-30"), pd.Timestamp("2025-12-31")], tmp_path / "qlib")
    copied = export / "sh510300.parquet"
    assert copied.is_file()
    assert sha256(source) == sha256(copied) == result["files"][0]["sha256"]
    assert result["calendar"] == {"days": 2, "first": "2025-12-30", "last": "2025-12-31", "dates": ["2025-12-30", "2025-12-31"], "source": "ft_v1_time_trading_calendar"}
    assert sorted(p.name for p in export.glob("*.parquet")) == ["sh510300.parquet"]


def test_manifest_hash_change_is_not_silently_rewritten(tmp_path):
    staging = tmp_path / "staging"
    source, manifest = _fixture_file(staging)
    frame = pd.read_parquet(source)
    frame["close"] += 1
    frame.to_parquet(source, index=False)
    with pytest.raises(ValueError, match="manifest hash"):
        prepare_qlib_inputs(staging, manifest, [pd.Timestamp("2025-12-30"), pd.Timestamp("2025-12-31")], tmp_path / "qlib")


def test_etf_command_uses_dedicated_route_without_stock_network(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"asset_type":"etf", "universe":["510300.SH", "159915.SZ"], "start_date":"20251230", "end_date":"20261230", "paths":{}}', encoding="utf-8")
    with mock.patch("ftshare_qlib.cli.FtShareClient") as stock:
        with mock.patch("ftshare_qlib.expansion.etf_runtime.run_etf", return_value={"status": "complete"}) as target:
            code = main(["etf", "--config", str(config), "--fetch", "--skip-research", "--workspace", str(tmp_path / "workspace")])
    assert code == 0
    stock.assert_not_called()
    args, kwargs = target.call_args
    assert kwargs["fetch_data"] is True
    assert kwargs["implement_research"] is False
    assert args[0]["universe"] == ["SH510300", "SZ159915"]
    assert args[1] == (tmp_path / "workspace").resolve()


def test_calendar_accepts_live_trade_dates_object(tmp_path):
    raw = tmp_path / "etf_raw"
    raw.mkdir()
    wrapper = {"request": {"kind": "calendar", "tool": "ft_v1_time_trading_calendar", "args": {"market": "cn", "start_date": 20251230, "end_date": 20251231}}, "response": {"code": 200, "data": {"market": "cn", "start_date": 20251230, "end_date": 20251231, "trade_dates": [20251231, 20251230]}}}
    (raw / "calendar__fixture.json").write_text(json.dumps(wrapper), encoding="utf-8")
    days, report = _calendar(raw, "20251230", "20251231")
    assert [str(day.date()) for day in days] == ["2025-12-30", "2025-12-31"]
    assert report["days"] == 2
