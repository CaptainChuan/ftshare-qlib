"""Deterministic, research-only split and LightGBM integration for ETF panels."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..io import atomic_bytes, atomic_json


def label_tail_report(panel: pd.DataFrame, label: str, horizon: int) -> list[dict[str, Any]]:
    """Check the final N actual session rows before dropping invalid features."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("label_horizon must be a positive integer")
    if label not in panel.columns:
        raise ValueError(f"Missing future-return label: {label}")
    if not isinstance(panel.index, pd.MultiIndex) or "datetime" not in panel.index.names:
        raise ValueError("Panel must have MultiIndex(instrument, datetime)")
    days = list(panel.index.get_level_values("datetime").unique().sort_values())
    if len(days) < horizon:
        raise ValueError("Not enough sessions for the final horizon check")
    report = []
    for date in days[-horizon:]:
        sub = panel.xs(date, level="datetime", drop_level=False)
        # xs may return empty only if an unexpected index implementation is used.
        if sub.empty:
            raise ValueError(f"No instrument rows at {pd.Timestamp(date).date()}")
        report.append({"date": str(pd.Timestamp(date).date()), "rows": int(len(sub)), "non_null_labels": int(sub[label].notna().sum())})
    if any(row["rows"] < 1 or row["non_null_labels"] != 0 for row in report):
        raise ValueError("Known future-label horizon must end in NaN for every instrument")
    return report


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _series_correlation(predicted: np.ndarray, actual: pd.Series) -> float | None:
    score = pd.Series(predicted, index=actual.index, dtype=float).corr(actual, method="spearman")
    return None if pd.isna(score) else float(score)


def fit_candidate(feature_panel: pd.DataFrame, config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Actually fit LightGBM on a forward-return panel and write verifiable evidence.

    The caller supplies engineered, aligned features (day or minute only allowed).
    This function does not fetch data, generate orders or invoke external agents.
    """
    if feature_panel.empty:
        raise ValueError("The supplied real feature panel is empty")
    horizon = int(config.get("label_horizon", 5))
    label = str(config.get("label_column", f"future_return_{horizon}d"))
    if label not in feature_panel.columns:
        candidates = [c for c in ["future_return_5d", "future_return"] if c in feature_panel.columns]
        if not candidates:
            raise ValueError(f"No actual {label} column in the engineered panel")
        label = candidates[0]
    tails = label_tail_report(feature_panel, label, horizon)
    excluded = {label, "label", "future_excess_5d", "future_risk_adjusted"}
    columns = [col for col in feature_panel.columns if col not in excluded and not str(col).startswith("_")]
    if not columns:
        raise ValueError("No engineering features are available")
    X = feature_panel.loc[:, columns].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(feature_panel[label], errors="raise")
    # Rolling warmups and unavailable NAV/share observations may legitimately
    # be NaN. They are retained in the evidence table, then excluded below when
    # all required feature columns are not available. Explicit infinities are
    # a hard data failure; no NaN is promoted to zero or silently extrapolated.
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Infinite engineered values cannot be silently fed to a model")
    dt = pd.DatetimeIndex(feature_panel.index.get_level_values("datetime"))
    first, last = dt.min(), dt.max()
    train_end = pd.Timestamp(config["train_end"])
    validation_end = pd.Timestamp(config["validation_end"])
    test_end = pd.Timestamp(config.get("test_end", config["validation_end"]))
    if not first < train_end < validation_end < last:
        raise ValueError("The configured temporal split does not bracket the real panel")
    if test_end < last:
        raise ValueError("Configured test_end precedes the actual data; it would silently truncate the sample")
    train_mask = dt <= train_end
    eval_mask = (dt > train_end) & (dt <= validation_end)
    test_mask = dt > validation_end
    valid = y.notna().to_numpy() & np.isfinite(y.to_numpy(dtype=float))
    counts = {key: int((mask & valid & X.notna().all(axis=1).to_numpy()).sum()) for key, mask in [("train_rows", train_mask), ("eval_rows", eval_mask), ("test_rows", test_mask)]}
    if min(counts.values()) < 20:
        raise ValueError(f"Insufficient true non-null training/evaluation observations: {counts}")
    selected = valid & X.notna().all(axis=1).to_numpy()
    X, y = X.loc[selected], y.loc[selected]
    dt = dt[selected]
    import lightgbm as lgb

    training = lgb.Dataset(X.loc[dt <= train_end], label=y.loc[dt <= train_end])
    parameters = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 8,
                  "min_data_in_leaf": 10, "verbosity": -1, "seed": int(config.get("seed", 20261231)),
                  "num_threads": 2, "feature_pre_filter": False}
    rounds = int(config.get("num_boost_round", 20))
    if rounds < 1:
        raise ValueError("num_boost_round must be positive")
    model = lgb.train(parameters, training, num_boost_round=rounds)
    metrics = {}
    for name, mask in [("validation", (dt > train_end) & (dt <= validation_end)), ("test", dt > validation_end)]:
        actual = y.loc[mask]
        pred = model.predict(X.loc[mask])
        metrics[name] = {"rows": int(len(actual)), "spearman": _series_correlation(pred, actual), "mae": float(np.mean(np.abs(pred - actual.to_numpy(dtype=float))))}
    output_dir.mkdir(parents=True, exist_ok=True)
    model_file = output_dir / "lightgbm_model.txt"
    # LightGBM's native filename API does not reliably support the user's
    # Unicode workspace paths. Serialize with the same native model builder,
    # write through Python, and prove that the persisted text can be reloaded.
    model_text = model.model_to_string(num_iteration=model.current_iteration())
    atomic_bytes(model_file, model_text.encode("utf-8"))
    persisted = lgb.Booster(model_str=model_file.read_text(encoding="utf-8"))
    if persisted.feature_name() != model.feature_name() or persisted.current_iteration() != model.current_iteration():
        raise RuntimeError("Persisted LightGBM model does not match the fitted booster")
    features = [f"{c}" for c in columns]
    report = {
        "status": "pass", "rows": int(len(X)), "feature_columns": len(columns), "features": features,
        "train_rows": counts["train_rows"], "eval_rows": counts["eval_rows"], "test_rows": counts["test_rows"],
        "split": {"train_end": str(train_end.date()), "validation_end": str(validation_end.date()), "test_end": str(test_end.date())},
        "label": {"column": label, "horizon": horizon, "semantics": f"T signal to T+{horizon} trading bar; tail {horizon} sessions all NaN"},
        "label_tail_report": tails, "metrics": metrics,
        "actual_model": {"library": "lightgbm", "version": lgb.__version__, "num_boost_round": rounds, "seed": int(config.get("seed", 20261231)),
                          "avg_absolute_training_loss": float(np.mean(np.abs(model.predict(X.loc[dt <= train_end]) - y.loc[dt <= train_end].to_numpy(dtype=float)))),
                          "artifact": str(model_file)},
        "usage_boundary": "Research-only model invocation. Not an investment recommendation, performance backtest, order instruction or production signal.",
    }
    result_file = output_dir / "baseline_result.json"
    atomic_json(result_file, report)
    report["artifact_file"] = str(result_file)
    return report
