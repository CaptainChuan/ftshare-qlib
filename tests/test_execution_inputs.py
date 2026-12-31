"""Actual-cache-only execution band validation; no SDK network required."""
import json
from pathlib import Path

import pandas as pd
import pytest

from ftshare_qlib.client import FtShareClient
from ftshare_qlib.expansion.execution_inputs import execution_limit_args, load_execution_limits


def cache_fixture(root: Path) -> tuple[Path, dict]:
    symbol = "510300.SH"
    args = execution_limit_args(symbol, "20261221", "20261222")
    path = FtShareClient(root)._cache_path("execution_limit_510300_SH", "ft_v1_stk_limit", args, True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"symbol": symbol, "instrument_type": "etf", "trade_date": 20261221, "pre_close": "4.078000", "up_limit": "4.486000", "down_limit": "3.670000"},
        {"symbol": symbol, "instrument_type": "etf", "trade_date": 20261222, "pre_close": "4.100000", "up_limit": "4.510000", "down_limit": "3.690000"},
    ]
    wrapper = {"request": {"kind": "execution_limit_510300_SH", "tool": "ft_v1_stk_limit", "args": args, "all_pages": True, "fetched_at": "2026-12-31T06:30:00+08:00"}, "response": {"code": 200, "data": rows}}
    path.write_text(json.dumps(wrapper), encoding="utf-8")
    return path, args


def test_cache_load_preserves_actual_date_band_identity_and_timestamp(tmp_path):
    path, _ = cache_fixture(tmp_path)
    frame, report = load_execution_limits(["510300.SH"], "20261221", "20261222", tmp_path, required_days=[pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-22")])
    assert frame.index.names == ["instrument", "datetime"]
    assert len(frame) == 2
    assert frame.loc[("SH510300", pd.Timestamp("2026-12-21")), "up_limit"] == 4.486
    assert frame.loc[("SH510300", pd.Timestamp("2026-12-22")), "down_limit"] == 3.69
    assert set(frame.index.get_level_values("instrument")) == {"SH510300"}
    assert report["sources"][0]["symbol"] == "510300.SH"
    assert frame.index.has_duplicates is False
    assert report["sources"][0]["cache_file"] == path.name
    assert report["sources"][0]["retrieved_at"] == "2026-12-31T06:30:00+08:00"
    assert report["cache_only_when_not_explicitly_fetched"] is True


def test_cache_missing_or_incomplete_calendar_refuses_silent_fetch_or_zero_fill(tmp_path):
    with pytest.raises(ValueError, match="run etf --fetch"):
        load_execution_limits(["510300.SH"], "20261221", "20261222", tmp_path)
    cache_fixture(tmp_path)
    with pytest.raises(ValueError, match="Incomplete actual price-band calendar"):
        load_execution_limits(["510300.SH"], "20261221", "20261222", tmp_path, required_days=[pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-22"), pd.Timestamp("2026-12-23")])


def test_non_etf_or_misdated_rows_never_get_promoted(tmp_path):
    path, args = cache_fixture(tmp_path)
    wrapper = json.loads(path.read_text(encoding="utf-8"))
    wrapper["response"]["data"][0]["instrument_type"] = "stock"
    path.write_text(json.dumps(wrapper), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot substitute"):
        load_execution_limits(["510300.SH"], "20261221", "20261222", tmp_path)
