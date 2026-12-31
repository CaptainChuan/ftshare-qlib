from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from test_normalize import (
    DAYS,
    END,
    START,
    OfflineTestCase,
    bar_rows,
    factor_rows,
    write_json,
)

from ftshare_qlib.normalize import normalize_symbol


PIPELINE_DEPS = all(importlib.util.find_spec(name) is not None for name in ("pyarrow", "duckdb"))
if PIPELINE_DEPS:
    import duckdb

    from ftshare_qlib.io import sha256
    from ftshare_qlib.pipeline import build_stage, get_pinned_script_dir, package_root


PACKAGE_ROOT = package_root() if PIPELINE_DEPS else None


def make_raw_case(root: Path, symbols=("600000.SH", "000001.SZ")) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "calendar.json", {"response": {"data": [{"trade_dates": ["20240102", "20240103", "20240106"]}]}})
    batch = []
    for symbol in symbols:
        batch.append({"symbol": symbol, "items": bar_rows(symbol)})
        write_json(
            root / f"factor_{normalize_symbol(symbol)}.json",
            {"response": {"data": factor_rows()}},
        )
    write_json(
        root / "day_batch_000.json",
        {"request": {"args": {"adjust_kind": "none"}}, "response": {"data": batch}},
    )


@unittest.skipUnless(PIPELINE_DEPS, "pipeline contract tests require preinstalled pyarrow and duckdb")
class PipelineContractTests(OfflineTestCase):
    def test_build_stage_two_symbols_creates_exactly_one_parquet_per_symbol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            staging = root / "stage"
            make_raw_case(raw)

            report = build_stage(raw, staging, ["SH600000", "SZ000001"], START, END)

            self.assertEqual(
                {path.name for path in staging.glob("*.parquet")},
                {"sh600000.parquet", "sz000001.parquet"},
            )
            for symbol in ("SH600000", "SZ000001"):
                path = staging / f"{symbol.lower()}.parquet"
                frame = pd.read_parquet(path)
                self.assertEqual(frame.shape[0], 3)
                self.assertEqual(frame["symbol"].unique().tolist(), [symbol])
                self.assertFalse(frame["date"].duplicated().any())
                self.assertIn("raw_volume", frame.columns)
                self.assertIn("turnover", frame.columns)
                np_dates = pd.to_datetime(frame["date"]).tolist()
                self.assertEqual(np_dates, DAYS)

            self.assertEqual({row["file"] for row in report["files"]}, {"sh600000.parquet", "sz000001.parquet"})
            self.assertEqual(report["calendar"]["days"], 3)
            self.assertTrue(all(row["ex_adj_factor_used"] is False for row in report["symbols"]))
            with duckdb.connect(str(staging / "canonical.duckdb"), read_only=True) as con:
                self.assertEqual(con.execute("SELECT count(*), count(DISTINCT symbol) FROM daily").fetchone(), (6, 2))
                self.assertEqual(con.execute("SELECT count(*) FROM trading_calendar").fetchone()[0], 3)

    def test_build_stage_rejects_unexpected_parquet_contamination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            staging = root / "stage"
            make_raw_case(raw)
            staging.mkdir()
            (staging / "sz999999.parquet").write_bytes(b"stale third-stock file")

            with self.assertRaisesRegex(ValueError, "Unexpected Parquet"):
                build_stage(raw, staging, ["SH600000", "SZ000001"], START, END)

    def test_get_pinned_script_dir_verifies_real_vendor_provenance(self):
        script_dir = get_pinned_script_dir()
        self.assertEqual(script_dir, PACKAGE_ROOT / "vendor" / "qlib-0.9.7" / "scripts")
        upstream = json.loads((script_dir.parent / "UPSTREAM.json").read_text(encoding="utf-8"))
        self.assertEqual(upstream["commit_or_tag"], "v0.9.7")
        for name in ("dump_bin.py", "check_data_health.py"):
            self.assertTrue((script_dir / name).is_file())
            self.assertEqual(sha256(script_dir / name), upstream["files"][name]["sha256"])

    def test_get_pinned_script_dir_rejects_version_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            package_root = Path(tmp)
            shutil.copytree(PACKAGE_ROOT / "vendor", package_root / "vendor")
            upstream_path = package_root / "vendor" / "qlib-0.9.7" / "UPSTREAM.json"
            upstream = json.loads(upstream_path.read_text(encoding="utf-8"))
            upstream["version"] = "0.9.6"
            write_json(upstream_path, upstream)
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                get_pinned_script_dir(package_root)

    def test_get_pinned_script_dir_rejects_script_hash_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            package_root = Path(tmp)
            shutil.copytree(PACKAGE_ROOT / "vendor", package_root / "vendor")
            dump = package_root / "vendor" / "qlib-0.9.7" / "scripts" / "dump_bin.py"
            dump.write_text(dump.read_text(encoding="utf-8") + "\n# offline hash-drift fixture\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Vendor hash differs"):
                get_pinned_script_dir(package_root)


if __name__ == "__main__":
    unittest.main()
