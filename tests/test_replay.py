"""Hand-computed replay accounting and model-artifact consumption checks."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ftshare_qlib.expansion.replay import score_from_saved_model, simulate_rebalance, _frequency_days


def test_weekly_and_monthly_keep_first_actual_score_as_initial_anchor():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-08", "2026-01-09", "2026-01-12"])
    assert list(_frequency_days(days, "weekly")) == list(pd.to_datetime(["2026-01-02", "2026-01-09", "2026-01-12"]))
    assert list(_frequency_days(days, "monthly")) == list(pd.to_datetime(["2026-01-02", "2026-01-12"]))
    with pytest.raises(ValueError, match="cannot be boolean"):
        _frequency_days(days, True)


def sample():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-08", "2026-01-09", "2026-01-12"])
    prices = pd.DataFrame({"A": [100, 100, 95, 95, 104.5], "B": [100, 110, 121, 121, 121]}, index=days)
    rankings = prices.copy()
    rankings["A"] = [0, 0, 3, 3, 3]
    rankings["B"] = [1, 1, 0, 1, 1]
    scores = rankings.stack().rename_axis(["datetime", "instrument"]).reorder_levels(["instrument", "datetime"]).sort_index()
    return prices, scores


def test_next_session_weight_path_is_hand_computed():
    prices, scores = sample()
    result = simulate_rebalance(prices, scores, frequency="daily", top_k=1, commission_bps=0, slippage_bps=0)
    summary = result["summary"]
    assert summary["terminal_equity"] == pytest.approx(1.21)
    assert summary["weight_change_sum"] == pytest.approx(3.0)
    assert summary["max_drawdown_ratio"] == pytest.approx(0.0)
    assert result["curve"]["equity"].tolist() == pytest.approx([1.0, 1.1, 1.1, 1.21])
    assert summary["events"][-1]["status"] == "no_next_session_proxy"


def test_transaction_costs_and_file_evidence(tmp_path):
    prices, scores = sample()
    result = simulate_rebalance(prices, scores, frequency="daily", top_k=1, commission_bps=0, slippage_bps=100, output_dir=tmp_path)
    # Initial 1% cost: 1*0.99; +10%; swap costs 2%: 1.0*1.1*0.98; final +10%.
    assert result["summary"]["terminal_equity"] == pytest.approx(1.173942)
    assert result["summary"]["modeled_cost_total"] == pytest.approx(0.03178)
    assert result["summary"]["max_drawdown_ratio"] == pytest.approx(-0.02)
    saved = pd.read_json(tmp_path / "rebalance_summary.json", typ="series")
    assert saved["terminal_equity"] == pytest.approx(1.173942)
    assert (tmp_path / "rebalance_curve.csv").is_file()


def test_capacity_is_not_silently_ignored():
    prices, scores = sample()
    turnover = pd.DataFrame(100.0, index=prices.index, columns=prices.columns)
    with pytest.raises(ValueError, match="capacity_exceeded"):
        simulate_rebalance(prices, scores, frequency="daily", top_k=1, commission_bps=0, slippage_bps=0, notional=1000.0, turnover=turnover, max_trade_fraction=0.005)


def test_saved_model_features_and_holdout_cutoff(tmp_path):
    import lightgbm as lgb
    days = pd.to_datetime(["2026-01-02", "2026-01-06"])
    idx = pd.MultiIndex.from_product([["A", "B"], days], names=["instrument", "datetime"])
    train = pd.DataFrame({"feat": [0.0, 1.0, 2.0, 3.0]}, index=idx)
    booster = lgb.train({"objective": "regression", "verbosity": -1}, lgb.Dataset(train, label=train["feat"]), num_boost_round=1)
    path = tmp_path / "model.txt"
    booster.save_model(str(path))
    # Non-ASCII production directories are read through their UTF-8 model text.
    unicode_path = tmp_path / "中文模型" / "lightgbm_model.txt"
    unicode_path.parent.mkdir()
    unicode_path.write_text(booster.model_to_string(), encoding="utf-8")
    unicode_scores = score_from_saved_model(unicode_path, train, ["feat"], days[0])
    assert len(unicode_scores) == 2
    scores = score_from_saved_model(path, train, ["feat"], days[0])
    assert len(scores) == 2
    assert set(scores.index.get_level_values("datetime")) == {days[1]}
    with pytest.raises(ValueError, match="feature names/order"):
        score_from_saved_model(path, train, ["wrong_feature"], days[0])
