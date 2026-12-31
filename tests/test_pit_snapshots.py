"""Offline snapshot fixtures are synthetic and never evidence of real CSI300 history."""
from __future__ import annotations

import copy
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from ftshare_qlib.expansion.pit import filter_universe, load_universe_csv  # noqa: E402
from ftshare_qlib.expansion.pit_snapshots import (  # noqa: E402
    OLE_MAGIC,
    collect_snapshots,
    map_component_symbol,
    serialize_pit_csv,
    to_pit_records,
    validate_snapshot_pages,
)


FIXTURE_SOURCE_A = "a" * 64
FIXTURE_SOURCE_B = "b" * 64
FIXTURE_DATE = "20240201"


def fixture_component(code="600000", *, date=FIXTURE_DATE, source=FIXTURE_SOURCE_A, weight=0.5):
    return {
        "component_code": code,
        "component_name": "离线合成证券",
        "date": date,
        "index_code": "000300",
        "url_hash": source,
        "weight": weight,
    }


def fixture_pages(rows=None, *, total=None, page_size=100):
    rows = [fixture_component(), fixture_component("000001")] if rows is None else rows
    total = len(rows) if total is None else total
    pages = []
    for number, offset in enumerate(range(0, len(rows), page_size), start=1):
        chunk = rows[offset : offset + page_size]
        page_count = max(1, (total + page_size - 1) // page_size)
        pages.append(
            {
                "code": 0,
                "data": {
                    "records": copy.deepcopy(chunk),
                    "page": number,
                    "page_size": page_size,
                    "pages": page_count,
                    "total": total,
                },
                "metadata": {"source": "offline_synthetic_fixture"},
            }
        )
    return pages


def validate_two(pages, **changes):
    arguments = {
        "index_code": "000300",
        "snapshot_date": FIXTURE_DATE,
        "expected_count": 2,
        "expected_source_id": FIXTURE_SOURCE_A,
    }
    arguments.update(changes)
    return validate_snapshot_pages(pages, **arguments)


class SnapshotValidationTests(unittest.TestCase):
    def test_complete_two_page_fixture_has_strict_identity_and_suffixes(self):
        pages = fixture_pages(page_size=1)
        rows = validate_two(pages)
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["symbol"] for row in rows], ["000001.SZ", "600000.SH"])
        self.assertEqual([row["weight"] for row in rows], [0.5, 0.5])
        for code, expected in (("688001", "688001.SH"), ("689001", "689001.SH"), ("300001", "300001.SZ")):
            self.assertEqual(map_component_symbol(code), expected)

    def test_index_weights_envelope_derives_missing_page_count(self):
        pages = fixture_pages(page_size=1)
        for page in pages:
            data = page["data"]
            data["index_weights"] = data.pop("records")
            del data["pages"]
        rows = validate_two(pages)
        self.assertEqual(len(rows), 2)

    def test_bare_code_rejects_foreign_or_already_suffixed_markets(self):
        for code in ("920001", "123456", "600000.SH", 600000, "６０００００"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                map_component_symbol(code)
        with self.assertRaisesRegex(ValueError, "market prefix"):
            validate_two(fixture_pages([fixture_component("920001"), fixture_component()]))

    def test_total_and_pagination_mismatch_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "total mismatch"):
            validate_two(fixture_pages(total=3))
        pages = fixture_pages(page_size=1)
        pages[1]["data"]["page"] = 1
        with self.assertRaisesRegex(ValueError, "sequence"):
            validate_two(pages)
        pages = fixture_pages()
        pages[0]["data"]["pages"] = 2
        with self.assertRaisesRegex(ValueError, "page count|pagination"):
            validate_two(pages)

    def test_truncated_page_and_duplicate_component_are_rejected(self):
        pages = fixture_pages(page_size=1)
        pages[1]["data"]["records"] = []
        with self.assertRaisesRegex(ValueError, "row count"):
            validate_two(pages)
        rows = [fixture_component(), fixture_component()]
        with self.assertRaisesRegex(ValueError, "Duplicate component_code"):
            validate_two(fixture_pages(rows, page_size=1))

    def test_wrong_id_missing_id_or_shared_id_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "url_hash"):
            validate_two(fixture_pages(), expected_source_id=FIXTURE_SOURCE_B)
        for value in (None, "", "not-a-hash", "A" * 64):
            with self.subTest(value=value):
                rows = [fixture_component(source=value), fixture_component("000001", source=value)]
                with self.assertRaisesRegex(ValueError, "url_hash"):
                    validate_two(fixture_pages(rows))
        rows = [fixture_component(), fixture_component("000001", source=FIXTURE_SOURCE_B)]
        with self.assertRaisesRegex(ValueError, "url_hash"):
            validate_two(fixture_pages(rows))

    def test_wrong_index_missing_or_mismatched_date_is_rejected(self):
        rows = [fixture_component(), fixture_component("000001")]
        rows[1]["index_code"] = "000905"
        with self.assertRaisesRegex(ValueError, "index_code identity"):
            validate_two(fixture_pages(rows))
        for date in (None, "20240202", "2024-02-30"):
            with self.subTest(date=date):
                rows = [fixture_component(), fixture_component("000001", date=date)]
                with self.assertRaises(ValueError):
                    validate_two(fixture_pages(rows))

    def test_weights_are_validated_without_normalization_or_rescaling(self):
        for weight in (-1, float("nan"), float("inf"), True, "unknown"):
            with self.subTest(weight=weight):
                rows = [fixture_component(weight=weight), fixture_component("000001")]
                with self.assertRaises(ValueError):
                    validate_two(fixture_pages(rows))
        rows = validate_two(fixture_pages([fixture_component(weight=0), fixture_component("000001", weight=2.5)]))
        self.assertEqual([row["weight"] for row in rows], [2.5, 0.0])

    def test_sensitive_payload_fields_are_never_persisted(self):
        pages = fixture_pages()
        pages[0]["request"] = {"headers": {"authorization": "offline synthetic secret"}}
        with self.assertRaisesRegex(ValueError, "credential field"):
            validate_two(pages)


class PitObservationTests(unittest.TestCase):
    def test_two_single_day_fixture_points_combine_without_overlap(self):
        records = []
        for date in ("20240201", "20240202"):
            rows = validate_two(fixture_pages())
            for row in rows:
                row["date"] = date
            records.extend(to_pit_records(rows, "2024-02-02T03:04:05Z"))
        self.assertEqual(len(records), 4)
        self.assertEqual({row["quality"] for row in records}, {"observed"})
        self.assertEqual({row["source_as_of"] for row in records}, {"2024-02-02T03:04:05+00:00"})
        with self.assertRaisesRegex(ValueError, "empty segment"):
            filter_universe(records, "20240201", "20240203", require_complete_history=True)

    def test_csv_round_trip_is_utf8_stable_and_weight_unchanged(self):
        rows = validate_two(fixture_pages())
        records = to_pit_records(rows, "2024-02-02T03:04:05Z")
        payload = serialize_pit_csv(records)
        self.assertTrue(payload.startswith(b"symbol,start_date,end_date,quality,source_as_of,weight\n"))
        self.assertEqual(payload.count(b"\n"), 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic_observations.csv"
            path.write_bytes(payload)
            self.assertEqual(load_universe_csv(path), records)


class OfflineCollectorTests(unittest.TestCase):
    def test_fake_sdk_collection_writes_only_observations_and_raw_bytes(self):
        collector = self

        class Response:
            status_code = 200
            content = OLE_MAGIC + b"offline-fixture-not-decoded-workbook"

        class Session:
            def get(self, url, **kwargs):
                self.url = url
                return Response()

        class Client:
            base_url = "https://offline.invalid/gateway/"
            headers = {}
            timeout = 1

            def __init__(self):
                self.session = Session()
                self.calls = []

            def index_weight_list(self, **kwargs):
                self.calls.append(kwargs)
                date = kwargs["date"]
                code = "600000" if date == "20240201" else "000001"
                return fixture_pages([fixture_component(code, date=date)], page_size=100)

        client = Client()
        specs = [
            {"index_code": "000300", "date": date, "expected_count": 1, "expected_source_id": FIXTURE_SOURCE_A}
            for date in ("20240201", "20240203")
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = collect_snapshots(client, tmp, specs)
            root = Path(tmp)
            self.assertEqual(result["api"]["actual_rows_total"], 2)
            self.assertFalse(result["coverage"]["continuous_history_proven"])
            self.assertEqual(result["csv"]["rows"], 2)
            self.assertFalse(result["strict_interval_gate"]["passed"])
            self.assertEqual(len(client.calls), 2)
            self.assertTrue(all(call["all_pages"] and call["max_pages"] == 4 for call in client.calls))
            for date, symbol in (("20240201", "sh600000"), ("20240203", "sz000001")):
                instrument = root / "provider" / "instruments" / f"index_000300_{date}.txt"
                self.assertEqual(instrument.read_text(encoding="utf-8"), f"{symbol}\t2024-02-{date[-2:]}\t2024-02-{date[-2:]}\n")
                original = root / "raw" / f"000300_{date}.legacy_xls"
                self.assertTrue(original.read_bytes().startswith(OLE_MAGIC))
                raw = json.loads((root / "raw" / f"000300_{date}.api_pages.json").read_text(encoding="utf-8"))
                self.assertEqual(raw[0]["metadata"]["source"], "offline_synthetic_fixture")
                snapshot = next(item for item in result["snapshots"] if item["date"] == date)
                collector.assertFalse(snapshot["original_source"]["cells_decoded"])
            self.assertEqual(load_universe_csv(root / "observations.csv"), filter_universe(load_universe_csv(root / "observations.csv"), "20240201", "20240203"))
            self.assertEqual(len(result["artifacts"]), 7)
            self.assertFalse(result["fixture"])
        # The fixture above is intentionally distinct from real API run reports.
        self.assertTrue(all("offline.invalid" not in json.dumps(call) for call in client.calls))


if __name__ == "__main__":
    unittest.main()
