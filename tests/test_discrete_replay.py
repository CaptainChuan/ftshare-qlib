"""Hand-computed discrete-unit replay, independent of market-data collection."""
import numpy as np
import pandas as pd
import pytest

from ftshare_qlib.expansion.discrete_replay import simulate_discrete_rebalance


def fixture(first="A", second="A", third=None, prices=None, days=None):
    third = third or second
    days = pd.to_datetime(days or ["2026-01-02", "2026-01-05", "2026-01-06"])
    values = prices or {"A": [1.0, 1.0, 1.0], "B": [1.0, 1.0, 1.0]}
    raw = pd.DataFrame(values, index=days)
    adjusted = raw.copy()
    rankings = raw.copy()
    selected = [first, second, *([third] * (len(days) - 2))]
    rankings["A"] = [2.0 if name == "A" else 1.0 for name in selected]
    rankings["B"] = [2.0 if name == "B" else 1.0 for name in selected]
    scores = rankings.stack().rename_axis(["datetime", "instrument"]).reorder_levels(["instrument", "datetime"]).sort_index()
    idx = pd.MultiIndex.from_product([["A", "B"], days], names=["instrument", "datetime"])
    limits = pd.DataFrame({"pre_close": 1.0, "up_limit": 20.0, "down_limit": 0.5}, index=idx)
    return adjusted, raw, scores, limits


def call(frame, limits=None, **kwargs):
    adjusted, raw, scores, bands = frame
    return simulate_discrete_rebalance(adjusted, raw, scores, limits if limits is not None else bands, **kwargs)


def test_fractional_target_below_one_lot_is_not_filled_or_hidden():
    result = call(fixture(), top_k=1, notional=90.0, frequency="daily", commission_bps=0, slippage_bps=0)
    assert result["summary"]["terminal_equity"] == pytest.approx(1.0)
    assert result["summary"]["final_proxy_quantities"] == {}
    assert result["summary"]["constraint_event_count"] > 0
    assert result["events"][0]["constraint_deltas"][0]["reason"] == "target_is_below_one_lot"


def test_one_lot_floor_and_fee_cash_reconciliation():
    frame = fixture(prices={"A": [1.0, 1.0, 1.1, 1.1], "B": [1.0, 1.0, 1.0, 1.0]}, days=["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"])
    # One +10% holding interval; desired count remains 900 after fees.
    adjusted = frame[0].copy()
    adjusted.iloc[2, 0] = 1.1
    raw = frame[1].copy()
    raw.iloc[2, 0] = 1.1
    frame = (adjusted, raw, frame[2], frame[3])
    result = call(frame, top_k=1, notional=999.0, frequency="daily", commission_bps=50, slippage_bps=0)
    assert result["summary"]["final_proxy_quantities"] == {"A": 900}
    assert result["summary"]["weight_change_sum"] == pytest.approx(900 / 999)
    assert result["summary"]["modeled_cost_total"] == pytest.approx(900 / 999 * 0.005)
    expected_equity = (900 * 1.1 + 99) / 999 - (900 / 999) * 0.005
    assert result["summary"]["terminal_equity"] == pytest.approx(expected_equity)
    assert result["summary"]["max_drawdown_ratio"] == pytest.approx(-900 / 999 * 0.005)


def test_lower_limit_sell_block_cannot_fabricate_buy_proceeds():
    frame = fixture(first="A", second="B", prices={"A": [1.0, 1.0, 1.0], "B": [1.0, 1.0, 1.0]})
    limits = frame[3].copy()
    limits.at[("A", pd.Timestamp("2026-01-06")), "down_limit"] = 1.0
    result = call(frame, limits, top_k=1, notional=1000.0, frequency="daily", commission_bps=0, slippage_bps=0)
    assert result["summary"]["final_proxy_quantities"] == {"A": 1000}
    last = next(event for event in reversed(result["events"]) if "constraint_deltas" in event)
    reasons = {entry["instrument"]: entry["reason"] for entry in last["constraint_deltas"]}
    assert reasons["A"] == "source_close_at_or_below_down_limit_blocks_sell"
    assert reasons["B"] == "dependent_sell_proceeds_unavailable"
    assert last["equity_after_cost"] == pytest.approx(1.0)
    assert result["curve"]["cash_weight"].min() >= 0


def test_upper_limit_blocks_a_new_buy_without_borrowing():
    frame = fixture()
    limits = frame[3].copy()
    # Keep both execution sessions at the upper band: no later unrestricted
    # session should be mistaken for an execution on the blocked date.
    for day in frame[0].index[1:]:
        limits.at[("A", day), "up_limit"] = 1.0
    result = call(frame, limits, top_k=1, notional=1000.0, frequency="daily", commission_bps=0, slippage_bps=0)
    assert result["summary"]["final_proxy_quantities"] == {}
    assert result["curve"]["equity"].tolist() == pytest.approx([1.0, 1.0])
    assert any(e["reason"] == "source_close_at_or_above_up_limit_blocks_buy" for e in result["events"][0]["constraint_deltas"])


def test_capacity_and_unknown_source_band_are_hard_failures():
    frame = fixture()
    turnover = pd.DataFrame({"A": [100.0, 100.0, 100.0], "B": [100.0, 100.0, 100.0]}, index=frame[0].index)
    with pytest.raises(ValueError, match="capacity_exceeded"):
        call(frame, top_k=1, notional=1000.0, max_trade_fraction=0.1, turnover=turnover)
    with pytest.raises(ValueError, match="Missing real source band|Price-band universe does not match"):
        call(frame, frame[3].iloc[0:0], top_k=1, notional=1000.0)


def test_fees_are_reserved_before_buys_and_charged_on_both_sides():
    result = call(fixture(first="A", second="B"), top_k=1, notional=1000.0, frequency="daily", commission_bps=50, slippage_bps=0)
    assert result["summary"]["final_proxy_quantities"] == {"B": 900}
    # First buy floor: min(1000, floor(1000/1.005/100)*100) = 900.
    # First turnover cost=0.0045; full A->B swap then costs 0.009.
    assert result["events"][0]["fee_budget_fraction"] < 1.0
    assert result["events"][0]["constraint_deltas"][0]["reason"] == "fee_budget_scaled_to_cash_and_whole_lots"
    assert result["summary"]["weight_change_sum"] == pytest.approx(2.7)
    assert result["summary"]["modeled_cost_total"] == pytest.approx(0.0135)
    assert result["summary"]["terminal_equity"] == pytest.approx(0.9865)
    assert result["summary"]["max_drawdown_ratio"] == pytest.approx(-0.0135)
    assert result["curve"]["cash_weight"].min() >= 0


def test_entry_cash_uses_raw_cost_then_rolls_adjusted_return_not_factor():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"])
    index = pd.MultiIndex.from_product([["A"], days], names=["instrument", "datetime"])
    scores = pd.Series([2.0, 2.0, 2.0], index=index)
    raw = pd.DataFrame({"A": [1.0, 1.0, 1.1]}, index=days)
    adjusted = pd.DataFrame({"A": [0.5, 0.5, 0.55]}, index=days)
    bands = pd.DataFrame({"pre_close": 1.0, "up_limit": 20.0, "down_limit": 0.5}, index=index)
    result = simulate_discrete_rebalance(adjusted, raw, scores, bands, frequency="daily", top_k=1, notional=1000.0, commission_bps=0, slippage_bps=0)
    # Entry is 1000 units at raw price 1, not only 500 adjusted-price units.
    assert result["curve"]["equity"].tolist() == pytest.approx([1.0, 1.1])
