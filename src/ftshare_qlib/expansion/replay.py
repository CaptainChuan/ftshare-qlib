"""Execution-time-aware historical replay without order instructions.

Weights are a test fixture/model evaluation setup, not a recommendation. Pricing
uses Qlib-adjusted close at the next observed session, not the signal-session
close. It is an adjusted-price engineering proxy, not a claim of executable fills.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .etf_pipeline import _day
from ..io import atomic_json


def score_from_saved_model(model_file: Path, panel: pd.DataFrame, feature_columns: list[str], validation_end: object) -> pd.Series:
    """Load a persisted fitted booster and score only after validation_end."""
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != ["instrument", "datetime"]:
        raise ValueError("Replay panel needs MultiIndex(instrument, datetime)")
    if panel.index.has_duplicates:
        raise ValueError("Replay panel has duplicate instrument-date rows")
    model_path = Path(model_file).resolve()
    if not model_path.is_file():
        raise ValueError(f"Missing trained booster artifact: {model_path}")
    cutoff = pd.Timestamp(validation_end)
    dates = pd.DatetimeIndex(panel.index.get_level_values("datetime"))
    import lightgbm as lgb

    booster = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
    actual_columns = booster.feature_name()
    if actual_columns != list(feature_columns):
        raise ValueError("Saved booster feature names/order differ from the declared candidate")
    predictions = booster.predict(panel.loc[:, actual_columns])
    result = pd.Series(predictions, index=panel.index, name=model_path.parent.name)
    return result[dates > cutoff].astype(float)


def _frequency_days(index: pd.DatetimeIndex, frequency: str | int) -> pd.DatetimeIndex:
    if isinstance(frequency, bool):
        raise ValueError("rebalance frequency cannot be boolean")
    if isinstance(frequency, int):
        if frequency < 1:
            raise ValueError("rebalance frequency must be positive")
        return index[::frequency]
    name = str(frequency).lower()
    if name == "daily":
        return index
    # Include the first actual score date as the initial partial-period anchor.
    # Otherwise, when a holdout starts late in a week/month, selecting only its
    # period-end can skip every held interval and produce a costs-only 'result'.
    # All selected dates must really exist in the source; no calendar is invented.
    initial = pd.DatetimeIndex([index[0]])
    if name in {"weekly", "w-fri", "w"}:
        later = pd.DatetimeIndex(index.to_series().groupby(index.to_period("W")).max())
        return initial.union(later).sort_values()
    if name in {"monthly", "m", "month"}:
        later = pd.DatetimeIndex(index.to_series().groupby(index.to_period("M")).max())
        return initial.union(later).sort_values()
    raise ValueError("frequency must be daily/weekly/monthly or a positive integer")


def simulate_rebalance(
    prices: pd.DataFrame,
    scores: pd.Series,
    *,
    frequency: str | int = "weekly",
    top_k: int = 3,
    commission_bps: float = 3.0,
    slippage_bps: float = 5.0,
    pick_weights: Callable[[pd.Series], pd.Series] | None = None,
    notional: float | None = None,
    turnover: pd.DataFrame | None = None,
    max_trade_fraction: float | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate only signal→next-session transitions and their weight/cost path."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        prices = prices.copy()
        prices.index = pd.DatetimeIndex(prices.index)
    prices = prices.sort_index()
    if prices.index.duplicated().any():
        raise ValueError("Price calendar must have no duplicates")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if prices.columns.empty or (notional is not None and (not np.isfinite(float(notional)) or float(notional) <= 0)):
        raise ValueError("Prices or notional are invalid")
    price_values = prices.to_numpy(dtype=float)
    if ((~np.isnan(price_values)) & ((~np.isfinite(price_values)) | (price_values <= 0))).any():
        raise ValueError("Adjusted prices must be finite and positive when observed")
    if not float(commission_bps) >= 0 or not float(slippage_bps) >= 0:
        raise ValueError("Fees must be nonnegative")
    cost_rate = (float(commission_bps) + float(slippage_bps)) / 10000
    if cost_rate >= 1:
        raise ValueError("The modeled one-way cost must be below 100%")
    if not isinstance(frequency, int):
        freq_name = {"w-fri": "weekly", "weekly": "weekly", "m": "monthly", "monthly": "monthly", "daily": "daily"}.get(str(frequency).lower())
        if freq_name is None:
            raise ValueError("Unsupported rebalance frequency")
        frequency = freq_name
    if max_trade_fraction is not None and (notional is None or turnover is None):
        raise ValueError("A declared turnover cap needs both notional and the daily money panel")
    if max_trade_fraction is not None and (not np.isfinite(float(max_trade_fraction)) or float(max_trade_fraction) <= 0):
        raise ValueError("max_trade_fraction must be finite and positive when supplied")
    if not isinstance(scores.index, pd.MultiIndex) or list(scores.index.names) != ["instrument", "datetime"]:
        raise ValueError("Scores must be Series(instrument, datetime)")
    signals = sorted(scores.index.get_level_values("datetime").unique().intersection(prices.index))
    if not signals:
        raise ValueError("No intersection between available model scores and prices")
    index = pd.DatetimeIndex(signals)
    signal_days = _frequency_days(index, frequency)
    weights = pd.Series(0.0, index=prices.columns)
    equity = 1.0
    last_exec = None
    curve = []
    events = []
    for signal_day in signal_days:
        later = prices.index[prices.index > signal_day]
        if later.empty:
            events.append({"signal_date": str(signal_day.date()), "status": "no_next_session_proxy"})
            continue
        execution_day = later[0]
        if pick_weights is None:
            candidates = scores.xs(signal_day, level="datetime", drop_level=True).sort_values(ascending=False)
            candidates = candidates[np.isfinite(candidates)]
            if len(candidates) < top_k:
                events.append({"signal_date": str(signal_day.date()), "status": "insufficient_valid_scores"})
                continue
            chosen = candidates.iloc[:top_k]
            target = pd.Series(0.0, index=prices.columns)
            target.loc[chosen.index] = 1.0 / top_k
        else:
            target = pick_weights(signal_day).reindex(prices.columns).fillna(0.0).astype(float)
            if (target < 0).any() or target.sum() > 1.000000001:
                raise ValueError("Selector must produce nonnegative total weights <= 1")
        if last_exec is not None:
            last_prices = prices.loc[last_exec]
            here_prices = prices.loc[execution_day]
            if weights.gt(0).any():
                ratio = here_prices / last_prices
                if ratio[weights.gt(0)].isna().any():
                    raise ValueError("Cannot evaluate a held position with missing price on the execution date")
                before = equity
                equity *= float(1.0 + (weights * (ratio - 1.0)).sum())
                if not np.isfinite(equity) or equity <= 0:
                    raise ValueError("Non-finite or invalid simulated portfolio value")
                weights = (weights * ratio) / (equity / before)
        # Check the modelled capacity before evaluating execution. No reduction,
        # partial fills or buying pressure is fabricated if the threshold fails.
        if notional is not None and max_trade_fraction is not None:
            if turnover is None:
                raise ValueError("Capacity evaluation requires the daily unadjusted money panel")
            traded_money = turnover.loc[execution_day]
            changes = (target - weights).abs() * equity * float(notional)
            observed = pd.to_numeric(traded_money, errors="coerce")
            missing = observed[changes.gt(0)].isna()
            if missing.any():
                raise ValueError("Cannot infer daily traded money needed for capacity checks")
            fractions = changes[changes > 0] / (observed[changes > 0] * float(max_trade_fraction))
            if (fractions > 1.0).any():
                raise ValueError(f"capacity_exceeded on {execution_day.date()}; simulated weight acquisition cannot be assumed executable")
        change = float((target - weights).abs().sum())
        cost = equity * change * cost_rate
        equity -= cost
        weights = target.copy()
        last_exec = execution_day
        curve.append({"date": str(execution_day.date()), "equity": float(equity), "cash_weight": float(1.0 - weights.sum())})
        events.append({"signal_date": str(signal_day.date()), "execution_date": str(execution_day.date()), "selected_count": int(target.gt(0).sum()), "weight_change": change, "modeled_cost": float(cost), "equity_after_cost": float(equity)})
    if not curve:
        raise ValueError("There is no complete next-session proxy interval to evaluate")
    curve_frame = pd.DataFrame(curve)
    wealth = pd.concat([pd.Series([1.0]), curve_frame["equity"]], ignore_index=True)
    drawdown = wealth / wealth.cummax() - 1
    summary = {
        "status": "completed", "frequency": frequency, "top_k": top_k,
        "completed_execution_intervals": len(curve),
        "commission_bps": float(commission_bps), "slippage_bps": float(slippage_bps),
        "weight_change_sum": float(sum(event.get("weight_change", 0.0) for event in events)),
        "modeled_cost_total": float(sum(event.get("modeled_cost", 0.0) for event in events)),
        "terminal_equity": float(equity), "max_drawdown_ratio": float(drawdown.min()),
        "modeled_notional": float(notional) if notional is not None else None,
        "capacity_state": "evaluated" if notional is not None and max_trade_fraction is not None else "not_evaluated_volumetric_capacity_requires_explicit_notional",
        "price_basis": "Qlib adjusted close at the next observed trading session; no actual execution assumption",
        "no_order_or_investment_advice": True,
        "events": events,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(output_dir / "rebalance_summary.json", summary)
        curve_frame.to_csv(output_dir / "rebalance_curve.csv", index=False, encoding="utf-8-sig")
    return {"summary": summary, "events": events, "curve": curve_frame}
