"""Offline PIT/universe contracts; fixtures never represent real CSI300 history."""
from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

from ftshare_qlib.expansion.pit import (  # noqa: E402
    STATIC_MODE,
    filter_universe,
    load_universe_csv,
    make_static_universe_records,
    read_universe_csv,
    render_instruments,
    validate_universe_records,
)


# Synthetic SH/SZ symbols and dates only: this is explicitly not an index list.
BATCHED_ROWS = [
    {
        "symbol": "600000.SH",
        "start_date": "2024-01-01",
        "end_date": "2024-01-31",
        "quality": "official",
        "source_as_of": "2024-01-01",
        "weight": 0.6,
    },
    {
        "symbol": "000001.SZ",
        "start_date": "2024-01-01",
        "end_date": "2024-01-31",
        "quality": "official",
        "source_as_of": "2024-01-01T08:00:00+08:00",
        "weight": 0.4,
    },
    {
        "symbol": "SH600000",
        "start_date": "20240201",
        "end_date": "20240229",
        "quality": "anchor",
        "source_as_of": "2024-02-01T00:00:00Z",
        "weight": 0.7,
    },
    {
        "symbol": "600519.SH",
        "start_date": "2024-02-01",
        "end_date": "2024-02-29",
        "quality": "verified",
        "source_as_of": "2024-02-01",
        "weight": 0.3,
    },
]


def one_row(**changes):
    row = copy.deepcopy(BATCHED_ROWS[0])
    row.update(changes)
    return row


class PitInputTests(unittest.TestCase):
    def test_csv_batches_normalize_and_keep_optional_weight(self):
        text = (
            "symbol,start_date,end_date,quality,source_as_of,weight\n"
            "600000.SH,2024-01-01,2024-01-31,OFFICIAL,2024-01-01,0.6\n"
            "000001.SZ,2024-01-01,2024-01-31,official,2024-01-01T08:00:00+08:00,\n"
            "\n"
            "SH600000,20240201,20240229,anchor,2024-02-01T00:00:00Z,0.7\n"
            "600519.SH,2024-02-01,2024-02-29,verified,2024-02-01,0.3\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic_history.csv"
            path.write_text(text, encoding="utf-8")
            records = load_universe_csv(path)
            self.assertEqual(read_universe_csv(path), records)
        self.assertEqual(len(records), 4)
        self.assertEqual([row["symbol"] for row in records], ["SH600000", "SH600000", "SH600519", "SZ000001"])
        self.assertIsNone(next(row for row in records if row["symbol"] == "SZ000001")["weight"])
        self.assertEqual(records[0]["quality"], "official")
        self.assertEqual(next(row for row in records if row["symbol"] == "SH600519")["source_as_of"], "2024-02-01")
        self.assertIn("+00:00", records[1]["source_as_of"])

    def test_csv_schema_is_exact_and_duplicates_fail(self):
        cases = {
            "missing_source": "symbol,start_date,end_date,quality\n600000.SH,2024-01-01,2024-01-31,official\n",
            "duplicate_column": "symbol,symbol,start_date,end_date,quality,source_as_of\n",
            "unexpected_column": "symbol,start_date,end_date,quality,source_as_of,secret\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for label, text in cases.items():
                with self.subTest(label=label):
                    path = Path(tmp) / f"{label}.csv"
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "schema|duplicate"):
                        load_universe_csv(path)

    def test_all_required_missing_values_fail_but_blank_weight_is_explicitly_optional(self):
        for field in ("symbol", "start_date", "end_date", "quality", "source_as_of"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "Missing|required"):
                    validate_universe_records([one_row(**{field: ""})])
        records = validate_universe_records([one_row(weight="")])
        self.assertIsNone(records[0]["weight"])

    def test_strict_symbols_empty_segments_and_impossible_dates_fail(self):
        bad_rows = [
            one_row(symbol="not-a-security"),
            one_row(start_date="2024-01-31", end_date="2024-01-01"),
            one_row(start_date="2024-02-30"),
            one_row(end_date="01/31/2024"),
        ]
        for row in bad_rows:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    validate_universe_records([row])

    def test_invalid_or_missing_source_as_of_fails_and_timezone_is_preserved(self):
        for source in ("", "latest", "2024-02-30", None):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "source_as_of|required"):
                    validate_universe_records([one_row(source_as_of=source)])
        row = validate_universe_records([one_row(source_as_of="2024-01-01T08:30:00+08:00")])[0]
        self.assertEqual(row["source_as_of"], "2024-01-01T08:30:00+08:00")

    def test_duplicate_and_inclusive_overlap_fail(self):
        base = one_row()
        duplicate = copy.deepcopy(base)
        overlap = one_row(start_date="2024-01-31", end_date="2024-02-15")
        for rows in ([base, duplicate], [base, overlap]):
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(ValueError, "Duplicate or overlapping"):
                    validate_universe_records(rows)
        # The next calendar day is a valid new batch, not an overlap.
        adjacent = one_row(start_date="2024-02-01", end_date="2024-02-15")
        self.assertEqual(len(validate_universe_records([base, adjacent])), 2)

    def test_weight_is_finite_nonnegative_and_never_boolean(self):
        for value in (float("nan"), float("inf"), -0.1, True, "unknown"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Weight|weight"):
                    validate_universe_records([one_row(weight=value)])
        self.assertEqual(validate_universe_records([one_row(weight=0)])[0]["weight"], 0.0)


class PitFilterTests(unittest.TestCase):
    def test_historical_batch_change_and_both_inclusive_boundaries(self):
        first = filter_universe(BATCHED_ROWS, "2024-01-31", require_complete_history=True)
        second = filter_universe(BATCHED_ROWS, "2024-02-01", require_complete_history=True)
        self.assertEqual({row["symbol"] for row in first}, {"SH600000", "SZ000001"})
        self.assertEqual({row["symbol"] for row in second}, {"SH600000", "SH600519"})
        self.assertTrue(all(row["start_date"] == row["end_date"] == "2024-01-31" for row in first))
        self.assertTrue(all(row["start_date"] == row["end_date"] == "2024-02-01" for row in second))

    def test_range_filter_clips_segments_and_complete_history_passes(self):
        selected = filter_universe(
            BATCHED_ROWS,
            "2024-01-15",
            "2024-02-15",
            require_complete_history=True,
        )
        self.assertEqual(len(selected), 4)
        self.assertEqual(min(row["start_date"] for row in selected), "2024-01-15")
        self.assertEqual(max(row["end_date"] for row in selected), "2024-02-15")
        self.assertEqual({row["weight"] for row in selected}, {0.3, 0.4, 0.6, 0.7})

    def test_missing_leading_trailing_and_internal_history_fail(self):
        with self.assertRaisesRegex(ValueError, "empty segment|absent"):
            filter_universe(BATCHED_ROWS, "2023-12-31", "2024-01-31", True)
        with self.assertRaisesRegex(ValueError, "empty segment|absent"):
            filter_universe(BATCHED_ROWS, "2024-01-01", "2024-03-01", True)
        gap = copy.deepcopy(BATCHED_ROWS)
        gap[0]["end_date"] = "2024-01-30"
        gap[1]["end_date"] = "2024-01-30"
        with self.assertRaisesRegex(ValueError, "2024-01-31"):
            filter_universe(gap, "2024-01-01", "2024-02-29", True)

    def test_empty_or_disjoint_history_fails_only_under_strict_gate(self):
        self.assertEqual(filter_universe([], "2024-01-01"), [])
        self.assertEqual(filter_universe(BATCHED_ROWS, "2025-01-01"), [])
        for rows in ([], BATCHED_ROWS):
            with self.subTest(rows=len(rows)):
                with self.assertRaisesRegex(ValueError, "absent"):
                    filter_universe(rows, "2025-01-01", require_complete_history=True)

    def test_estimated_drift_current_and_unknown_quality_never_become_pit(self):
        for quality in ("estimated", "drift", "current", "unknown"):
            with self.subTest(quality=quality):
                row = one_row(quality=quality)
                # Non-strict inspection retains the quality for audit, not promotion.
                inspected = filter_universe([row], "2024-01-15")
                self.assertEqual(inspected[0]["quality"], quality)
                with self.assertRaisesRegex(ValueError, "quality is not proven"):
                    filter_universe([row], "2024-01-15", require_complete_history=True)

    def test_static_mode_cannot_claim_complete_pit_history(self):
        static = make_static_universe_records(["600000.SH", "000001.SZ"], "2024-01-01", "2024-03-31", "2026-12-31")
        self.assertEqual(len(filter_universe(static, "2024-02-01", mode=STATIC_MODE)), 2)
        with self.assertRaisesRegex(ValueError, "cannot satisfy"):
            filter_universe(static, "2024-01-01", "2024-03-31", True, STATIC_MODE)


class QlibInstrumentTests(unittest.TestCase):
    def test_render_has_lowercase_tab_separated_inclusive_rows_and_real_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = Path(tmp) / "provider"
            metadata = render_instruments(BATCHED_ROWS, provider, "synthetic", True)
            path = provider / "instruments" / "synthetic.txt"
            payload = path.read_bytes()
            lines = payload.decode("utf-8").splitlines()
            # A Windows temp path can be reached through its 8.3 alias.
            # The contract is the same resolved file, not an incidental alias.
            self.assertEqual(Path(metadata["path"]).resolve(), path.resolve())
            self.assertEqual(len(lines), 4)
            self.assertTrue(all(len(line.split("\t")) == 3 for line in lines))
            self.assertEqual(lines[0], "sh600000\t2024-01-01\t2024-01-31")
            self.assertEqual(lines[-1], "sz000001\t2024-01-01\t2024-01-31")
            self.assertTrue(all(line.split("\t")[0].islower() for line in lines))
            self.assertNotIn("weight", payload.decode("utf-8"))
            self.assertNotIn("nan", payload.decode("utf-8").lower())
            self.assertEqual(metadata["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(metadata["data_version"], "sha256:" + metadata["sha256"])
            self.assertEqual(metadata["date_range"], "inclusive")
            self.assertTrue(metadata["historical_membership_proven"])

    def test_render_quality_gate_blocks_even_when_completeness_is_not_requested(self):
        for quality in ("estimated", "drift", "current", "unknown"):
            with self.subTest(quality=quality), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "quality is not proven"):
                    render_instruments([one_row(quality=quality)], tmp, "blocked", False)
                self.assertFalse((Path(tmp) / "instruments" / "blocked.txt").exists())

    def test_explicit_static_full_window_is_labeled_not_pit(self):
        static = make_static_universe_records(
            ["600000.SH", "000001.SZ"],
            "2024-01-01",
            "2024-03-31",
            "2026-12-31",
        )
        with tempfile.TemporaryDirectory() as tmp:
            provider = Path(tmp)
            metadata = render_instruments(static, provider, "static_demo", True, mode=STATIC_MODE)
            self.assertEqual(metadata["universe_kind"], "explicit_static_not_pit")
            self.assertFalse(metadata["historical_membership_proven"])
            self.assertEqual(metadata["rows"], 2)
            text = (provider / "instruments" / "static_demo.txt").read_text(encoding="utf-8")
            self.assertEqual(
                text.splitlines(),
                [
                    "sh600000\t2024-01-01\t2024-03-31",
                    "sz000001\t2024-01-01\t2024-03-31",
                ],
            )

    def test_static_partial_segment_fails_complete_window(self):
        static = make_static_universe_records(["600000.SH", "000001.SZ"], "2024-01-01", "2024-03-31", "2026-12-31")
        static[0]["end_date"] = "2024-03-30"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "full-window"):
                render_instruments(static, tmp, "static_demo", True, mode=STATIC_MODE)

    def test_noncomplete_mode_does_not_silently_fill_a_gap(self):
        rows = [one_row(end_date="2024-01-15")]
        with tempfile.TemporaryDirectory() as tmp:
            metadata = render_instruments(rows, tmp, "partial", False)
            text = Path(metadata["path"]).read_text(encoding="utf-8")
            self.assertEqual(text, "sh600000\t2024-01-01\t2024-01-15\n")
            self.assertFalse(metadata["require_complete_window"])
            with self.assertRaisesRegex(ValueError, "empty segment"):
                render_instruments(rows, tmp, "partial", True, start_date="2024-01-01", end_date="2024-01-31")

    def test_output_is_confined_and_siblings_never_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = Path(tmp) / "provider"
            instruments = provider / "instruments"
            instruments.mkdir(parents=True)
            target = instruments / "chosen.txt"
            target.write_bytes(b"old target\n")
            sibling = instruments / "all.txt"
            sibling.write_bytes(b"do not replace\n")
            outside = provider / "features.bin"
            outside.write_bytes(b"do not touch")
            render_instruments(BATCHED_ROWS, provider, "chosen", True)
            self.assertNotEqual(target.read_bytes(), b"old target\n")
            self.assertEqual(sibling.read_bytes(), b"do not replace\n")
            self.assertEqual(outside.read_bytes(), b"do not touch")
            self.assertEqual({path.name for path in instruments.iterdir()}, {"all.txt", "chosen.txt"})

    def test_invalid_names_and_validation_failure_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = Path(tmp)
            instruments = provider / "instruments"
            instruments.mkdir()
            target = instruments / "safe.txt"
            target.write_bytes(b"known good\n")
            for name in ("../safe", "safe.txt", "a/b", ".hidden", "", "a" * 65):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "Instrument name"):
                        render_instruments(BATCHED_ROWS, provider, name, True)
            with self.assertRaisesRegex(ValueError, "quality is not proven"):
                render_instruments([one_row(quality="estimated")], provider, "safe", True)
            self.assertEqual(target.read_bytes(), b"known good\n")
            self.assertEqual([path.name for path in instruments.iterdir()], ["safe.txt"])

    def test_render_rejects_empty_window_and_inverted_explicit_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "No effective"):
                render_instruments(BATCHED_ROWS, tmp, "none", False, start_date="2025-01-01", end_date="2025-01-02")
            with self.assertRaisesRegex(ValueError, "Invalid requested window"):
                render_instruments(BATCHED_ROWS, tmp, "bad", False, start_date="2025-01-02", end_date="2025-01-01")


if __name__ == "__main__":
    unittest.main()
