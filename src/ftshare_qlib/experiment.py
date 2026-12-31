"""Minimal, explicitly non-performance, research smoke test on the new provider."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io import atomic_json


def validate_label_tail(labels: pd.DataFrame, expected_dates: list[pd.Timestamp]) -> list[dict]:
    """Require the known final exchange dates and actual, nonempty NaN labels."""
    observations = []
    for date in expected_dates[-2:]:
        day = pd.Timestamp(date)
        if day not in labels.index.get_level_values("datetime"):
            raise ValueError(f"Expected final exchange date is absent from labels: {day.date()}")
        current = labels.xs(day, level="datetime", drop_level=False, axis=0)
        if current.empty or current.shape[1] < 1 or not current.isna().all().all():
            raise AssertionError("Last two dates must exist, include instruments, and have NaN T+1/T+2 labels")
        observations.append({"date": str(day.date()), "instrument_rows": int(current.shape[0]), "non_null_labels": int(current.notna().sum().sum())})
    return observations


def alpha158_smoke(provider: Path, out: Path, instruments: str = "all") -> dict:
    import qlib
    from qlib.contrib.data.handler import Alpha158
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(provider), region=REG_CN, expression_cache=None, dataset_cache=None)
    times = list(pd.Timestamp(x) for x in D.calendar(freq="day"))
    if len(times) < 100:
        raise ValueError("Need at least 100 calendar days for Alpha158 rolling features and a split")
    handler = Alpha158(instruments=instruments, start_time=times[0], end_time=times[-1], fit_start_time=times[0], fit_end_time=times[int(len(times) * 0.65)], infer_processors=[])
    labels = handler.fetch(col_set="label")
    features = handler.fetch(col_set="feature")
    if features.empty or labels.empty:
        raise ValueError("Generated Alpha158 data is empty")
    if len(features.columns) != 158:
        raise AssertionError(f"Expected exactly 158 Alpha158 features, got: {len(features.columns)}")
    out.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out / "alpha158_labels.csv", encoding="utf-8-sig")
    split_at = int(len(times) * 0.65)
    training = handler.fetch(data_key=handler.DK_L).reset_index()
    train = training[training["datetime"] <= times[split_at]]
    if train.empty:
        raise ValueError("Training split is empty")
    label_tail = validate_label_tail(labels, times)
    last_days = [row["date"] for row in label_tail]
    atomic_json(out / "alpha158_summary.json", {
        "status": "pass", "handler": "qlib.contrib.data.handler.Alpha158", "qlib_version": getattr(qlib, "__version__", "?"),
        "instruments": instruments, "datetime_range": [str(times[0].date()), str(times[-1].date())],
        "feature_rows": int(features.shape[0]), "label_rows": int(labels.shape[0]), "feature_columns": int(features.shape[1]),
        "label": handler.get_label_config()[0][0], "label_semantics": "T+1 close to T+2 close; last two labels NaN by construction",
        "last_two_dates": last_days, "learn_rows_in_train": int(len(train)),
        "tail_label_diagnostics": label_tail,
        "claimer": "Only verifies field generation and labels; no return ranking, no investment advice, no orders, no backtest performance claim.",
    })
    panel = features.join(labels, how="inner").dropna()
    train = panel.loc[panel.index.get_level_values("datetime") <= times[split_at]]
    test = panel.loc[panel.index.get_level_values("datetime") > times[split_at]]
    if min(len(train), len(test)) < 20:
        raise ValueError("Insufficient non-NaN Alpha158 samples for training/test smoke")
    import lightgbm as lgb
    train_set = lgb.Dataset(train[features.columns], label=train[label_name] if (label_name := labels.columns[0]) else train["LABEL0"])
    model = lgb.train({"objective": "regression", "learning_rate": 0.06, "num_leaves": 8, "min_data_in_leaf": 10, "verbosity": -1, "seed": 20261230, "num_threads": 2}, train_set, num_boost_round=20)
    pred = model.predict(test[features.columns])
    score = pd.Series(pred, index=test.index)
    corr = score.corr(test[labels.columns[0]], method="spearman")
    atomic_json(out / "lightgbm_smoke.json", {"status": "pass", "num_boost_round": 20, "num_leaves": 8,
        "train_rows": int(len(train)), "test_rows": int(len(test)), "features": int(len(features.columns)),
        "time_split": str(times[split_at].date()), "label": labels.columns[0], "spearman_diagnostic": None if np.isnan(corr) else float(corr),
        "disclosure": "One frozen, tiny data-path smoke only. Not a backtest, not a strategy metric, not evidence of return. No performance ranking or live signal."})
    return {"features": features.shape, "labels": labels.shape, "columns": len(features.columns), "labels_file": str(out / "alpha158_labels.csv")}
