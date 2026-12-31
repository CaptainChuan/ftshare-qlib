"""Runtime smoke for a built current-main Qlib wheel and synthetic provider."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


TESTED_CASES: list[str] = []


def record(name: str) -> None:
    TESTED_CASES.append(name)


def expects(exception, callback, name: str) -> None:
    try:
        callback()
    except exception:
        record(name)
    else:
        raise AssertionError(f"expected {exception.__name__}: {name}")


class NotAllowlisted:
    """A serializable synthetic type that is not in Qlib's pickle allowlist."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    import qlib
    source = args.source.resolve()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    installed = Path(qlib.__file__).resolve()
    assert installed.is_relative_to(Path(sys.prefix).resolve()), installed
    assert not installed.is_relative_to(source), installed
    assert int(args.commit, 16) > 0 and len(args.commit) == 40

    from qlib.data._libs import expanding, rolling
    values = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    assert rolling.rolling_mean(values, 2).dtype == np.float64
    assert expanding.expanding_mean(values).dtype == np.float64
    # Current main's Cython Rolling/Mean prefix returns the available mean.
    # Validate that actual contract, not an older Qlib initial-NaN convention.
    np.testing.assert_allclose(rolling.rolling_mean(values, 2), [1.0, 1.5, 3.0])
    np.testing.assert_allclose(expanding.expanding_mean(values), [1.0, 1.5, 7.0 / 3.0])
    record("native-cython-rolling-expanding-call")

    source_data = work / "source"
    provider = work / "provider"
    source_data.mkdir(exist_ok=True)
    dates = pd.bdate_range("2024-02-05", periods=12)
    symbols = ["SH600000", "SZ000001"]
    for number, symbol in enumerate(symbols, start=1):
        index = np.arange(len(dates), dtype=float)
        close = 10.0 + number + index / 4
        frame = pd.DataFrame({
            "date": dates, "symbol": symbol, "open": close - 0.025,
            "high": close + 0.1, "low": close - 0.1, "close": close,
            "volume": 10000.0 + index * 100.0, "factor": 1.0,
        })
        if number == 1:
            frame = frame.drop(index=3)
        frame.to_csv(source_data / f"{symbol.lower()}.csv", index=False)
    command = [
        sys.executable, str(source / "scripts" / "dump_bin.py"), "dump_all",
        "--data_path", str(source_data), "--qlib_dir", str(provider),
        "--max_workers", "1", "--symbol_field_name", "symbol", "--date_field_name", "date",
        "--include_fields", "open,high,low,close,volume,factor",
    ]
    completed = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=600)
    if completed.returncode:
        raise RuntimeError("current-main dump failed; stderr tail: " + completed.stderr[-1500:])
    assert (provider / "calendars" / "day.txt").is_file()
    assert (provider / "instruments" / "all.txt").is_file()
    binary = provider / "features" / symbols[0].lower() / "close.day.bin"
    raw = np.fromfile(binary, dtype="<f4")
    # dump_bin.py prepends the calendar start index, then the float32 values.
    # It is a header in the storage layout, not the first observed close.
    expected_close = [11.0, 11.25, 11.5, np.nan, 12.0, 12.25, 12.5, 12.75, 13.0, 13.25, 13.5, 13.75]
    assert raw[0] == 0, "the storage start index must be the first calendar day"
    assert raw.size == len(dates) + 1, (raw.size, len(dates))
    np.testing.assert_allclose(raw[1:], expected_close, equal_nan=True)
    record("current-main-real-dump-structure-scheme-little-endian")

    from qlib.data import D
    qlib.init(provider_uri=str(provider), expression_cache=None, dataset_cache=None)
    assert len(D.calendar(freq="day")) == len(dates)
    actual = D.features(symbols, ["$close", "Mean($close, 2)"], freq="day", disk_cache=False)
    # The local provider retains the complete calendar, with a missing
    # observation represented by NaN rather than silently removed or filled.
    observed = actual.loc[symbols[0], "$close"]
    assert observed.index.equals(pd.DatetimeIndex(dates)), observed.index.to_list()
    assert observed.index.nunique() == len(dates)
    assert np.isnan(observed.iloc[3])
    assert observed.notna().sum() == len(dates) - 1
    assert actual.loc[symbols[0]].iloc[4]["Mean($close, 2)"] > 0
    assert len(actual.loc[symbols[1]]) == len(dates)
    bounded = D.features(symbols, ["$close"], start_time=dates[4], end_time=dates[7], freq="day")
    assert bounded.index.get_level_values("datetime").nunique() == 4
    record("provider-string-date-bounds-missing-observation-expression")
    qlib.init(provider_uri={"day": str(provider)}, expression_cache=None, dataset_cache=None)
    assert len(D.calendar(freq="day")) == len(dates)
    record("provider-scheme-dict-day")
    from qlib.data.expression_parser import ExpressionSyntaxError
    expects(ExpressionSyntaxError,
            lambda: D.features(symbols, ["__import__('os')"], freq="day"),
            "expression-arbitrary-python-rejected")

    module = work / "trusted_module.py"
    marker = work / "module_executed.txt"
    module.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('executed', encoding='ascii')\n"
        "TEST_VALUE = 42\n",
        encoding="utf-8",
    )
    from qlib.utils.mod import get_module_by_module_path
    expects(PermissionError, lambda: get_module_by_module_path(str(module)), "trust-default-denies-before-execution")
    assert not marker.exists()
    expects(TypeError, lambda: get_module_by_module_path(str(module, trusted="true")), "trust-nonboolean-rejected")
    assert not marker.exists()
    loaded = get_module_by_module_path(str(module), trusted=True)
    assert loaded.TEST_VALUE == 42 and marker.read_text(encoding="ascii") == "executed"
    record("trust-explicit-bool-permits-reviewed-fixture")

    from qlib.utils.pickle_utils import restricted_pickle_load
    pickle_file = work / "synthetic_frame.pkl"
    safe = pd.DataFrame({"close": [1.0, 2.0]})
    safe.to_pickle(pickle_file)
    with pickle_file.open("rb") as stream:
        pd.testing.assert_frame_equal(restricted_pickle_load(stream), safe)
    record("restricted-dataframe-load")
    import pickle
    with pickle_file.open("wb") as stream:
        pickle.dump(NotAllowlisted(), stream)
    def denied():
        with pickle_file.open("rb") as stream:
            restricted_pickle_load(stream)
    expects(pickle.UnpicklingError, denied, "restricted-custom-class-no-fallback")

    from qlib.workflow import R
    with R.start(uri=(work / "mlruns").as_uri(), experiment_name="synthetic-restricted-load"):
        R.save_objects(**{"frame.pkl": safe})
        reloaded = R.load_object("frame.pkl")
        pd.testing.assert_frame_equal(reloaded, safe)
    record("workflow-recorder-restricted-dataframe-load")

    expected_roots = {"source", "provider", "mlruns", "synthetic_frame.pkl", "trusted_module.py", "module_executed.txt"}
    assert expected_roots <= {entry.name for entry in work.iterdir()}
    summary = {
        "status": "pass", "commit": args.commit, "qlib_version": qlib.__version__,
        "distribution_version": importlib.metadata.version("pyqlib"),
        "installed_package_outside_source": True,
        "synthetic_instruments": len(symbols), "synthetic_calendar_days": len(dates),
        "checks_executed": TESTED_CASES, "check_count": len(TESTED_CASES),
        "output_directory": "temporary isolated synthetic work root",
        "private_market_data_used": False, "ftshare_network_called": False,
        "full_upstream_75_jobs_run": False,
    }
    (work / "main_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
