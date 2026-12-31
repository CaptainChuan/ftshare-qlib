"""Conservative historical unit/lot execution proxy, never an order service."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .replay import _frequency_days
from ..io import atomic_json


def _positive_lot(value: Any, instrument: str) -> int:
    if isinstance(value, bool):
        raise ValueError("Lot size must be a positive integer")
    try:
        lot = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Lot size must be a positive integer") from exc
    if lot <= 0 or float(value) != lot:
        raise ValueError("Lot size must be a positive integer")
    return lot


def _lot_map(lot_size: int | Mapping[str, int], instruments: pd.Index) -> pd.Series:
    values = pd.Series(lot_size, index=instruments) if isinstance(lot_size, int) else pd.Series({key: (lot_size.get(key, 100) if key in lot_size else 100) for key in instruments})
    return pd.Series({key: _positive_lot(values[key], str(key)) for key in instruments})


def _price_frame(frame: pd.DataFrame, name: str, columns: pd.Index) -> pd.DataFrame:
    if set(frame.columns) != set(columns):
        raise ValueError(f"{name} instruments must exactly match the score/price universe")
    result = frame.copy().sort_index()
    if result.index.duplicated().any():
        raise ValueError(f"{name} has duplicate execution dates")
    result.index = pd.DatetimeIndex(result.index)
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="raise")
    values = result.to_numpy(dtype=float)
    if ((~np.isnan(values)) & (~np.isfinite(values) | (values <= 0))).any():
        raise ValueError(f"{name} must have finite positive values when observed")
    return result


def simulate_discrete_rebalance(
    prices: pd.DataFrame,
    raw_prices: pd.DataFrame,
    scores: pd.Series,
    price_limits: pd.DataFrame,
    *,
    frequency: str | int = "weekly",
    top_k: int = 3,
    commission_bps: float = 3.0,
    slippage_bps: float = 5.0,
    pick_weights: Callable[[pd.Series], pd.Series] | None = None,
    notional: float = 1_000_000.0,
    turnover: pd.DataFrame | None = None,
    max_trade_fraction: float | None = None,
    lot_size: int | Mapping[str, int] = 100,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Apply source bands, whole-lot floors, realized sell proceeds, and costs.

    Units are a coarse research approximation, not a shareholder ledger. Qlib
    adjusted prices value the proxy positions; source raw close is used only for
    lot sizing and cash/capacity calculations. Corporate-action quantity changes
    are not modeled. A desired non-whole-lot delta is dropped, never promoted to
    an executable trade; a missing sell proceeds blocks dependent buys.
    """
    if not np.isfinite(float(notional)) or float(notional) <= 0:
        raise ValueError("Discrete notional must be finite and positive")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    cost_rate = (float(commission_bps) + float(slippage_bps)) / 10000
    if not np.isfinite(cost_rate) or not 0 <= cost_rate < 1:
        raise ValueError("Fees must be non-negative and sum to less than 100%")
    if max_trade_fraction is not None and (not np.isfinite(float(max_trade_fraction)) or not 0 < float(max_trade_fraction) <= 1):
        raise ValueError("max_trade_fraction must be in (0, 1]")
    if max_trade_fraction is not None and turnover is None:
        raise ValueError("A declared capacity cap needs observed daily raw traded money")
    if not isinstance(scores.index, pd.MultiIndex) or list(scores.index.names) != ["instrument", "datetime"]:
        raise ValueError("Scores must be Series(instrument, datetime)")
    if scores.index.has_duplicates:
        raise ValueError("Duplicate score rows are not allowed")
    prices = _price_frame(prices, "Adjusted prices", prices.columns)
    raw_prices = _price_frame(raw_prices, "Raw execution prices", prices.columns)
    lots = _lot_map(lot_size, prices.columns)
    if not isinstance(price_limits.index, pd.MultiIndex) or list(price_limits.index.names) != ["instrument", "datetime"]:
        raise ValueError("Price bands need a unique MultiIndex(instrument, datetime)")
    if price_limits.index.has_duplicates:
        raise ValueError("Duplicate source price bands")
    if set(price_limits.index.get_level_values("instrument").unique()) != set(prices.columns):
        raise ValueError("Price-band universe does not match the Qlib price universe")
    for column in ("pre_close", "up_limit", "down_limit"):
        if column not in price_limits.columns:
            raise ValueError(f"Real source band field is missing: {column}")
    limits = price_limits[["pre_close", "up_limit", "down_limit"]].copy()
    for column in limits.columns:
        limits[column] = pd.to_numeric(limits[column], errors="raise")
    if turnover is not None:
        turnover = _price_frame(turnover, "Daily raw traded amount", prices.columns)
    signals = sorted(scores.index.get_level_values("datetime").unique().intersection(prices.index))
    if not signals:
        raise ValueError("No actual score/price sessions intersect")
    signal_days = _frequency_days(pd.DatetimeIndex(signals), frequency)
    quantities = pd.Series(0, index=prices.columns, dtype="int64")
    # Money is costed on raw execution close. Its later returns are rolled
    # with adjusted-price ratios; the absolute arbitrary Qlib factor is never
    # reinterpreted as the acquisition cost or instant portfolio return.
    position_values = pd.Series(0.0, index=prices.columns)
    cash = 1.0
    last_execution = None
    curves, events = [], []
    for signal_day in signal_days:
        next_days = prices.index[prices.index > signal_day]
        if next_days.empty:
            events.append({"signal_date": str(signal_day.date()), "status": "no_next_session_proxy"})
            continue
        execution_day = next_days[0]
        adjusted = prices.loc[execution_day]
        raw = raw_prices.loc[execution_day]
        if last_execution is not None:
            if quantities.gt(0).any():
                ratios = adjusted / prices.loc[last_execution]
                if ratios[position_values.abs().gt(0)].isna().any():
                    raise ValueError("Cannot value held proxy units without adjusted prices")
                position_values = position_values * ratios
        if pick_weights is None:
            ranked = scores.xs(signal_day, level="datetime", drop_level=True).sort_values(ascending=False)
            ranked = ranked[np.isfinite(ranked)]
            if len(ranked) < top_k:
                events.append({"signal_date": str(signal_day.date()), "status": "insufficient_valid_scores"})
                continue
            selection = ranked.iloc[:top_k]
            target_weights = pd.Series(0.0, index=prices.columns)
            target_weights.loc[selection.index] = 1.0 / top_k
        else:
            target_weights = pick_weights(signal_day).reindex(prices.columns).fillna(0.0).astype(float)
            if (target_weights < 0).any() or target_weights.sum() > 1.000000001:
                raise ValueError("Target weights must be nonnegative and sum to no more than one")
        equity_before = cash + float(position_values.sum() / notional)
        if not np.isfinite(equity_before) or equity_before <= 0:
            raise ValueError("Invalid pre-execution proxy equity")
        target_units = (target_weights * equity_before * float(notional) / (raw * lots)).map(np.floor).fillna(0).astype("int64") * lots
        delta = target_units - quantities
        permitted = delta.copy()
        blocked_reasons = pd.Series("", index=prices.columns, dtype=object)
        for instrument in prices.columns:
            unrounded_lots = float(target_weights[instrument] * equity_before * notional / (raw[instrument] * lots[instrument])) if np.isfinite(raw[instrument]) else 0.0
            if unrounded_lots > 0 and target_units[instrument] == 0 and quantities[instrument] == 0:
                blocked_reasons[instrument] = "target_is_below_one_lot"
        for instrument in prices.columns:
            if not np.isfinite(raw[instrument]) or raw[instrument] <= 0:
                raise ValueError(f"Cannot size {instrument} without a real unadjusted price")
            try:
                band = price_limits.xs((instrument, execution_day), level=("instrument", "datetime"))
            except KeyError as exc:
                raise ValueError(f"Missing real source band for {instrument} on {execution_day.date()}") from exc
            lower, upper, previous = (float(band[column].iloc[0]) for column in ("down_limit", "up_limit", "pre_close"))
            if not all(np.isfinite(value) and value > 0 for value in (lower, upper, previous)) or lower > upper:
                raise ValueError(f"Invalid real source price band for {instrument}")
            if lower > previous or previous > upper:
                raise ValueError(f"Source previous close is outside its limit bands for {instrument}")
            if delta[instrument] > 0 and raw[instrument] >= upper:
                permitted[instrument] = 0
                blocked_reasons[instrument] = "source_close_at_or_above_up_limit_blocks_buy"
            elif delta[instrument] < 0 and raw[instrument] <= lower:
                permitted[instrument] = 0
                blocked_reasons[instrument] = "source_close_at_or_below_down_limit_blocks_sell"
        # Only completed sell deltas can fund buys. Implicitly using proceeds of
        # a lower-limit-blocked sale would manufacture cash and short positions.
        sell_proceeds = float((-permitted.clip(upper=0) * raw).sum())
        buy_cost = float((permitted.clip(lower=0) * raw).sum())
        free_cash = float(notional * cash + sell_proceeds - buy_cost)
        if free_cash < -1e-8:
            for instrument in prices.columns[permitted.gt(0)]:
                permitted[instrument] = 0
                blocked_reasons[instrument] = "dependent_sell_proceeds_unavailable"
        if max_trade_fraction is not None:
            for instrument in prices.columns[permitted.ne(0)]:
                observed = float(turnover.loc[execution_day, instrument])
                if not np.isfinite(observed) or observed <= 0:
                    raise ValueError(f"Cannot evaluate real capacity for {instrument}")
                planned_money = abs(float(permitted[instrument] * raw[instrument]))
                if planned_money > observed * float(max_trade_fraction) + 1e-9:
                    raise ValueError(f"capacity_exceeded for {instrument} on {execution_day.date()}")
        # Liquidity was checked against the unscaled requested deltas. Only
        # after that gate do we apply the modelled fee budget. This prevents a
        # hidden fee-driven downsize being used to excuse an illiquid rebalance.
        # All selected buys share the same proportional budget, rather than
        # filling the first instrument and starving the remaining positions.
        available_after_sell_fees = float(notional * cash + sell_proceeds * (1 - cost_rate))
        fee_budget_fraction = 1.0
        if buy_cost > 0:
            # Fees on both selling and buying are accounted for; acceptance of
            # a lot has to fit remaining cash, never an implicit debit balance.
            fee_budget_fraction = max(0.0, min(1.0, available_after_sell_fees / (buy_cost * (1 + cost_rate))))
            for instrument in prices.columns[permitted.gt(0)]:
                affordable = int(np.floor(permitted[instrument] * fee_budget_fraction / lots[instrument]) * lots[instrument])
                if affordable < permitted[instrument]:
                    permitted[instrument] = affordable
                    blocked_reasons[instrument] = blocked_reasons[instrument] or "fee_budget_scaled_to_cash_and_whole_lots"
        constraints = []
        for instrument in prices.columns:
            if permitted[instrument] != delta[instrument]:
                constraints.append({"instrument": instrument, "requested_delta": int(delta[instrument]), "allowed_delta": int(permitted[instrument]), "reason": blocked_reasons[instrument] or "lot_rounding_not_executable"})
            elif blocked_reasons[instrument]:
                constraints.append({"instrument": instrument, "requested_delta": 0, "allowed_delta": 0, "reason": blocked_reasons[instrument]})
        traded_raw = float((permitted * raw).sum())
        weight_change = float((permitted.abs() * raw).sum() / notional)
        modeled_cost = weight_change * cost_rate
        cash = cash - traded_raw / float(notional) - modeled_cost
        if not np.isfinite(cash) or cash < -1e-8:
            raise AssertionError("Execution constraints produced invalid cash")
        quantities = (quantities + permitted).astype("int64")
        position_values = quantities * raw
        equity_after = cash + float(position_values.sum() / notional)
        if not np.isfinite(equity_after) or equity_after <= 0:
            raise ValueError("Invalid post-execution proxy equity")
        last_execution = execution_day
        curves.append({"date": str(execution_day.date()), "equity": equity_after, "cash_weight": max(float(cash / equity_after), 0.0)})
        events.append({
            "signal_date": str(signal_day.date()), "execution_date": str(execution_day.date()),
            "status": "completed_with_constraints" if constraints else "completed",
            "selected_count": int(quantities.gt(0).sum()), "weight_change": weight_change,
            "modeled_cost": modeled_cost, "equity_after_cost": equity_after,
            "fee_budget_fraction": float(fee_budget_fraction),
            "requested_delta_units": {str(k): int(v) for k, v in delta[delta.ne(0)].items()},
            "completed_delta_units": {str(k): int(v) for k, v in permitted[permitted.ne(0)].items()},
            "constraint_deltas": constraints,
        })
    if not curves:
        raise ValueError("No complete execution interval in this discrete proxy")
    curve = pd.DataFrame(curves)
    wealth = pd.concat([pd.Series([1.0]), curve["equity"]], ignore_index=True)
    drawdown = wealth / wealth.cummax() - 1
    summary = {
        "status": "completed", "execution_model": "discrete_lot_v1", "frequency": frequency, "top_k": top_k,
        "completed_execution_intervals": len(curve), "commission_bps": float(commission_bps), "slippage_bps": float(slippage_bps),
        "weight_change_sum": float(sum(event.get("weight_change", 0.0) for event in events)),
        "modeled_cost_total": float(sum(event.get("modeled_cost", 0.0) for event in events)),
        "terminal_equity": float(equity_after), "max_drawdown_ratio": float(drawdown.min()),
        "modeled_notional": float(notional),
        "capacity_state": "evaluated_with_raw_trading_money" if max_trade_fraction is not None else "not_evaluated_without_declared_capacity_fraction",
        "constraint_event_count": int(sum(len(event.get("constraint_deltas", [])) for event in events)),
        "final_proxy_quantities": {str(k): int(v) for k, v in quantities[quantities.ne(0)].items()},
        "raw_execution_price": "Observed unadjusted close on the next actual session, used for lot sizing, cash, and capacity",
        "position_valuation": "Raw execution-cost basis rolled by Qlib adjusted-return ratios; arbitrary factor levels are not acquisition cost or an actual shareholder ledger",
        "lot_size_default": 100, "rounding": "floor desired absolute quantities to a whole-lot multiple",
        "limit_rule": "at closing proxy: upper limit blocks new buys; lower limit blocks sales; dependent buys need available cash",
        "partial_fill_assumption": False, "negative_cash_permitted": False,
        "fee_budget_policy": "Reserve sell and buy fees first; proportionally floor buy quantities to cash and whole-lot multiples. Liquidity is evaluated before this budget scaling.",
        "corporate_action_quantity_adjustment": "not_modeled_not_a_real_shareholder_ledger",
        "actual_daily_limit_or_fractional_order_guarantee": False,
        "no_order_or_investment_advice": True, "events": events,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(output_dir / "rebalance_summary.json", summary)
        curve.to_csv(output_dir / "rebalance_curve.csv", index=False, encoding="utf-8-sig")
    return {"summary": summary, "events": events, "curve": curve}
