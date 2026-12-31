"""Inspect synthetic Alpha158 validity without relaxing production checks."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True, type=Path)
    args = parser.parse_args()
    import qlib
    from qlib.constant import REG_CN
    from qlib.contrib.data.handler import Alpha158
    from qlib.data import D

    qlib.init(provider_uri=str(args.provider.resolve()), region=REG_CN, expression_cache=None, dataset_cache=None)
    times = list(pd.Timestamp(item) for item in D.calendar(freq="day"))
    split_at = int(len(times) * 0.65)
    handler = Alpha158(
        instruments="all", start_time=times[0], end_time=times[-1],
        fit_start_time=times[0], fit_end_time=times[split_at], infer_processors=[],
    )
    features = handler.fetch(col_set="feature")
    labels = handler.fetch(col_set="label")
    panel = features.join(labels, how="inner").dropna()
    train = panel.loc[panel.index.get_level_values("datetime") <= times[split_at]]
    test = panel.loc[panel.index.get_level_values("datetime") > times[split_at]]
    print(f"calendar_days={len(times)};split_at={split_at};features={features.shape}")
    print(f"complete_train_rows={len(train)};complete_test_rows={len(test)}")
    finite = features.notna().sum().sort_values()
    print("least_non_null_columns=" + repr(finite.head(15).to_dict()))
    print("all_null_columns=" + repr(features.columns[features.isna().all()].tolist()))
    train_raw = features.loc[features.index.get_level_values("datetime") <= times[split_at]]
    test_raw = features.loc[features.index.get_level_values("datetime") > times[split_at]]
    print(f"raw_train_rows={len(train_raw.dropna())};raw_test_rows={len(test_raw.dropna())}")


if __name__ == "__main__":
    main()
