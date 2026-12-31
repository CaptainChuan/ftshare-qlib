from __future__ import annotations

import datetime as dt
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

from test_client import FakeResponse, FakeSession, ok

from ftshare_qlib.client import FtShareClient, MCPError, sdk_base_url


TZ = dt.timezone(dt.timedelta(hours=8))
DAY_MS = 86_400_000


def timestamp(day: dt.date, hour: int, minute: int = 0) -> int:
    return int(dt.datetime.combine(day, dt.time(hour, minute), tzinfo=TZ).timestamp() * 1000)


def day(value: str | int | dt.date) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.datetime.strptime(str(value), "%Y%m%d").date()


def dates(start: str | int, end: str | int) -> list[dt.date]:
    first, last = day(start), day(end)
    return [first + dt.timedelta(days=index) for index in range((last - first).days + 1)]


def bar(date: dt.date, index: int) -> dict:
    return {
        "ts_millis_open": timestamp(date, 9, 30),
        "ts_millis": timestamp(date, 15),
        "open": str(10 + index),
        "high": str(11 + index),
        "low": str(9 + index),
        "close": str(10.5 + index),
        "turnover": "100000.25",
        "volume": 10000 + index,
    }


class OfflineEtfTransport:
    """Shape-preserving local responses; never opens a socket."""

    def __init__(self, symbols: list[str]):
        self.symbols = symbols
        self.session = FakeSession(default=self.respond)
        self.forward_missing_bar = False
        self.description_symbols: list[str] | None = None

    def envelope(self, data):
        return FakeResponse({"code": 0, "message": "success", "data": data})

    @staticmethod
    def page_rows(params: dict, rows: list[dict], source: str) -> dict:
        # The service deliberately caps the first request to two records. The
        # adapter must use this server value for page 2, not offset/limit.
        page_size = 2
        page = int(params.get("page", 1))
        return {
            "pageNum": page,
            "pageSize": page_size,
            "pages": math.ceil(len(rows) / page_size),
            "total": len(rows),
            "total_pages": math.ceil(len(rows) / page_size),
            "total_items": len(rows),
            source: rows[(page - 1) * page_size : page * page_size],
        }

    def respond(self) -> FakeResponse:
        call = self.session.calls[-1]
        url, params = call["url"], call["params"]
        suffix = url.removeprefix(sdk_base_url())
        if suffix == "api/v1/market/data/time/trading-calendar":
            return self.envelope([{"trade_dates": ["20260101", "20260102", "20260105", "20260106"]}])
        if suffix == "api/v2/market/data/etf-description-all":
            symbols = self.symbols if self.description_symbols is None else self.description_symbols
            rows = [
                {
                    "symbol": symbol,
                    "name": f"Offline ETF {index}",
                    "inception_date": "2020-01-02",
                    "tracking_index": "Offline Index",
                    "supports_t0": index % 2 == 0,
                }
                for index, symbol in enumerate(symbols)
            ]
            return self.envelope(self.page_rows(params, rows, "items"))
        if suffix in {"api/v2/market/data/etf-candlesticks/batch", "api/v2/market/data/etf_minutes/batch"}:
            minute = suffix == "api/v2/market/data/etf_minutes/batch"
            first = dt.datetime.fromtimestamp(params["since_ts_millis"] / 1000, TZ).date()
            last = dt.datetime.fromtimestamp(params["until_ts_millis"] / 1000, TZ).date()
            groups = []
            symbols = params["symbols"].split(",") if isinstance(params["symbols"], str) else params["symbols"]
            for index, symbol in enumerate(symbols):
                rows = [bar(value, index) for value in dates(first, last)]
                if not minute and params["adjust_kind"] == "forward" and self.forward_missing_bar:
                    rows = rows[:-1]
                groups.append({"symbol": symbol, "total": len(rows), "items": rows})
            return self.envelope(groups)
        if suffix in {
            "api/v1/market/data/etf-adjust-factor",
            "api/v2/market/data/etf-net-value",
            "api/v2/market/data/etf-share",
        }:
            code = params.get("symbol", params.get("etf_code")).split(".")[0]
            market = params.get("symbol", params.get("etf_code")).split(".")[1]
            rows = []
            for value in dates(params["start_date"], params["end_date"]):
                if suffix == "api/v1/market/data/etf-adjust-factor":
                    row = {
                        "symbol": f"{code}.{market}",
                        "trade_date": value.strftime("%Y%m%d"),
                        "adj_factor": 1.01,
                        "cumulative_adj_factor": 1.02,
                    }
                elif suffix == "api/v2/market/data/etf-net-value":
                    row = {
                        "trade_code": f"{code}.OF",
                        "publish_date": (value + dt.timedelta(days=1)).strftime("%Y%m%d"),
                        "nav_date": value.strftime("%Y%m%d"),
                        "unit_nav": "1.2345",
                        "accumulated_nav": "1.3456",
                    }
                else:
                    row = {
                        "trade_code": f"{code}.{market}",
                        "trade_date": value.strftime("%Y%m%d"),
                        "statistics_period": "日",
                        "fund_share": "12000000",
                        "purchase_shares": "100",
                        "redemption_shares": "20",
                    }
                rows.append(row)
            source = "records" if suffix == "api/v1/market/data/etf-adjust-factor" else "items"
            return self.envelope(self.page_rows(params, rows, source))
        raise AssertionError(f"Unexpected offline request route: {suffix}")


class EtfClientContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = Path(self.tmp.name)
        self.etf_raw = self.raw / "etf_raw"
        self.universe = [f"SH{510000 + index:06d}" for index in range(21)]
        self.expected_symbols = [f"{510000 + index:06d}.SH" for index in range(21)]
        self.fixture = OfflineEtfTransport(self.expected_symbols)
        self.client = FtShareClient(self.raw, session=self.fixture.session, workers=1)
        self.old_key = os.environ.get("FTSHARE_API_KEY")
        os.environ["FTSHARE_API_KEY"] = "offline-test-token-not-a-credential"

    def tearDown(self):
        if self.old_key is None:
            os.environ.pop("FTSHARE_API_KEY", None)
        else:
            os.environ["FTSHARE_API_KEY"] = self.old_key
        self.tmp.cleanup()

    @property
    def calls(self) -> list[dict]:
        return self.fixture.session.calls

    def route(self, suffix: str) -> list[dict]:
        return [call for call in self.calls if call["url"] == sdk_base_url() + suffix]

    def records(self, pattern: str, root: Path | None = None) -> list[dict]:
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((root or self.etf_raw).glob(pattern))]

    def gather(self, universe=None, **kwargs):
        options = {"minute_start": "20260105", "minute_end": "20260106", **kwargs}
        requested = universe or self.universe
        api_symbols = [f"{symbol[2:]}.{symbol[:2]}" if "." not in symbol else symbol for symbol in requested]
        self.fixture.description_symbols = list(dict.fromkeys(self.expected_symbols + api_symbols))
        return self.client.gather_etf(requested, "20260101", "20260103", **options)

    def test_twenty_one_symbols_all_batches_routes_fields_counts_and_raw_isolation(self):
        result = self.gather()

        daily = self.route("api/v2/market/data/etf-candlesticks/batch")
        self.assertEqual(len(daily), 4)
        expected_since, expected_until = timestamp(day(20260101), 0), timestamp(day(20260103), 0) + DAY_MS - 1
        expected_batches = [self.expected_symbols[:20], self.expected_symbols[20:]]
        for index, expected_batch in enumerate(expected_batches):
            pair = [call for call in daily if call["params"]["symbols"] == ",".join(expected_batch)]
            self.assertEqual({call["params"]["adjust_kind"] for call in pair}, {"none", "forward"})
            self.assertEqual(len(pair), 2)
            for call in pair:
                self.assertEqual(call["params"]["interval_unit"], "day")
                self.assertEqual(call["params"]["since_ts_millis"], expected_since)
                self.assertEqual(call["params"]["until_ts_millis"], expected_until)
                self.assertEqual(call["params"]["limit"], 400)
            raw_record = self.records(f"etf_day_batch_{index:03d}__*.json")
            forward_record = self.records(f"etf_forward_batch_{index:03d}__*.json")
            self.assertEqual(len(raw_record), 1)
            self.assertEqual(len(forward_record), 1)
            raw_groups = raw_record[0]["response"]["data"]
            forward_groups = forward_record[0]["response"]["data"]
            self.assertEqual([group["symbol"] for group in raw_groups], expected_batch)
            self.assertEqual([group["symbol"] for group in forward_groups], expected_batch)
            self.assertEqual(sum(len(group["items"]) for group in raw_groups), len(expected_batch) * 3)
            self.assertEqual(
                {row["ts_millis"] for group in raw_groups for row in group["items"]},
                {row["ts_millis"] for group in forward_groups for row in group["items"]},
            )
        self.assertEqual(len(self.route("api/v2/market/data/stock-candlesticks/batch")), 0)

        minute_calls = self.route("api/v2/market/data/etf_minutes/batch")
        self.assertEqual(len(minute_calls), 2)
        for call, expected_batch in zip(minute_calls, expected_batches):
            self.assertEqual(call["params"], {
                "symbols": ",".join(expected_batch),
                "since_ts_millis": timestamp(day(20260105), 0),
                "until_ts_millis": timestamp(day(20260106), 0) + DAY_MS - 1,
                "interval_value": 60,
                "adjust_kind": "none",
            })
        self.assertEqual(
            sum(event["rows"] for event in result["events"] if event["kind"].startswith("etf_minute_60_")), 42
        )

        for suffix, parameter, count in (
            ("api/v1/market/data/etf-adjust-factor", "symbol", 42),
            ("api/v2/market/data/etf-net-value", "etf_code", 42),
            ("api/v2/market/data/etf-share", "etf_code", 42),
        ):
            calls = self.route(suffix)
            self.assertEqual(len(calls), count)
            self.assertEqual({call["params"][parameter] for call in calls}, set(self.expected_symbols))
            self.assertTrue(all("offset" not in call["params"] and "limit" not in call["params"] for call in calls))
            for symbol in self.expected_symbols:
                pages = [call for call in calls if call["params"][parameter] == symbol]
                self.assertEqual([call["params"]["page"] for call in pages], [1, 2])
                self.assertEqual(pages[1]["params"]["page_size"], 2)
        self.assertTrue(all(call["params"]["page_size"] == 2000 for call in self.route("api/v1/market/data/etf-adjust-factor") if call["params"]["page"] == 1))
        self.assertTrue(all(call["params"]["stati_perd"] == "日" for call in self.route("api/v2/market/data/etf-share")))

        for code in self.expected_symbols:
            safe = code.replace(".", "_")
            nav = self.records(f"etf_nav_{safe}__*.json")[0]
            share = self.records(f"etf_share_{safe}__*.json")[0]
            factor = self.records(f"etf_factor_{safe}__*.json")[0]
            self.assertEqual(len(nav["response"]["data"]["items"]), 3)
            self.assertEqual(nav["response"]["data"]["total_pages"], 1)
            for row in nav["response"]["data"]["items"]:
                self.assertEqual(row["trade_code"], f"{code[:6]}.OF")
                self.assertEqual(row["unit_nav"], "1.2345")
                self.assertNotEqual(row["publish_date"], row["nav_date"])
            self.assertEqual(share["response"]["data"]["items"][0]["fund_share"], "12000000")
            self.assertEqual(share["response"]["data"]["items"][0]["statistics_period"], "日")
            self.assertEqual(len(factor["response"]["data"]["records"]), 3)

        calendar = self.route("api/v1/market/data/time/trading-calendar")[0]
        self.assertEqual(calendar["params"], {"market": "cn", "start_date": 20260101, "end_date": 20260103})
        self.assertEqual(result["calendar"]["request"]["tool"], "ft_v1_time_trading_calendar")
        self.assertEqual(len(list(self.raw.glob("calendar__*.json"))), 1)
        self.assertEqual(list(self.raw.glob("day_batch_*.json")), [])
        self.assertEqual(list(self.raw.glob("etf_*.json")), [])
        self.assertEqual(len(list(self.etf_raw.glob("etf_day_batch_*.json"))), 2)
        self.assertEqual(len(list(self.etf_raw.glob("etf_forward_batch_*.json"))), 2)
        self.assertEqual(len(list(self.etf_raw.glob("etf_minute_60_*.json"))), 2)
        for prefix in ("etf_factor_", "etf_nav_", "etf_share_"):
            self.assertEqual(len(list(self.etf_raw.glob(prefix + "*.json"))), 21)
        self.assertEqual(len(list(self.etf_raw.glob("etf_description__*.json"))), 1)
        description = self.records("etf_description__*.json")[0]
        for row in description["response"]["data"]["items"]:
            self.assertIn("inception_date", row)
            self.assertIn("tracking_index", row)
            self.assertIn("supports_t0", row)
        for prefix, tool, expected_events, expected_rows in (
            ("etf_day_batch_", "ft_v2_etf_candlesticks_batch", 2, 63),
            ("etf_forward_batch_", "ft_v2_etf_candlesticks_batch", 2, 63),
            ("etf_factor_", "ft_v1_etf_adjust_factor", 21, 63),
            ("etf_nav_", "ft_v2_etf_net_value", 21, 63),
            ("etf_share_", "ft_v2_etf_share", 21, 63),
            ("etf_description", "ft_v2_etf_description_all", 1, 21),
        ):
            events = [event for event in result["events"] if event["kind"].startswith(prefix)]
            self.assertEqual(len(events), expected_events)
            self.assertEqual({event["tool"] for event in events}, {tool})
            self.assertEqual(sum(event["rows"] for event in events), expected_rows)
        self.assertEqual(sum(event["groups"] for event in result["events"] if event["kind"].startswith("etf_day_batch_")), 21)
        self.assertTrue(all(event["directory"] == "etf_raw" for event in result["events"] if event["kind"] != "calendar"))
        secret = os.environ["FTSHARE_API_KEY"].encode()
        self.assertNotIn(secret, b"".join(path.read_bytes() for path in self.raw.rglob("*.json")))

    def test_minute_chunking_covers_five_natural_days_and_both_symbol_batches(self):
        result = self.gather(minute_start="2026-01-01", minute_end="2026-01-05")
        calls = self.route("api/v2/market/data/etf_minutes/batch")
        expected_batches = [self.expected_symbols[:20], self.expected_symbols[20:]]
        self.assertEqual(len(calls), 4)
        expected_windows = [
            (timestamp(day(20260101), 0), timestamp(day(20260103), 0) + DAY_MS - 1),
            (timestamp(day(20260104), 0), timestamp(day(20260105), 0) + DAY_MS - 1),
        ]
        expected_calls = {
            (expected_since, expected_until, len(expected_batch))
            for expected_batch in expected_batches
            for expected_since, expected_until in expected_windows
        }
        observed_calls = {
            (call["params"]["since_ts_millis"], call["params"]["until_ts_millis"], len(call["params"]["symbols"].split(",")))
            for call in calls
        }
        self.assertEqual(observed_calls, expected_calls)
        for call in calls:
            params = call["params"]
            self.assertEqual(params["interval_value"], 60)
            self.assertLess(params["until_ts_millis"] - params["since_ts_millis"], 3 * DAY_MS)
            self.assertLessEqual(len(params["symbols"].split(",")), 20)
        for expected_batch in expected_batches:
            batch_calls = [call for call in calls if call["params"]["symbols"] == ",".join(expected_batch)]
            self.assertEqual(len(batch_calls), 2)
            self.assertEqual(
                {(call["params"]["since_ts_millis"], call["params"]["until_ts_millis"]) for call in batch_calls},
                set(expected_windows),
            )
        self.assertEqual(
            [event["kind"] for event in result["events"] if event["kind"].startswith("etf_minute_60_")],
            [f"etf_minute_60_{index:03d}" for index in range(4)],
        )
        self.assertEqual(sum(len(group["items"]) for record in self.records("etf_minute_60_*.json") for group in record["response"]["data"]), 105)

    def test_cache_hit_and_explicit_refresh_do_not_cross_stock_cache(self):
        first = self.gather(["SH510300"], minute_start=None, minute_end=None)
        before = len(self.calls)
        second = self.gather(["SH510300"], minute_start=None, minute_end=None)
        self.assertEqual(len(self.calls), before)
        self.assertFalse(any(event["cached"] for event in first["events"]))
        self.assertTrue(any(event["cached"] and event["kind"] == "etf_description" for event in second["events"]))
        third = self.gather(["SH510300"], minute_start=None, minute_end=None, refresh=True)
        self.assertGreater(len(self.calls), before)
        self.assertFalse(any(event["cached"] for event in third["events"][-len(first["events"]):]))
        self.assertEqual(len(list(self.etf_raw.glob("etf_day_batch_*.json"))), 1)
        self.assertEqual(len(list(self.etf_raw.glob("etf_forward_batch_*.json"))), 1)
        self.assertEqual(list(self.raw.glob("day_batch_*.json")), [])

    def test_description_paginates_list_envelope_using_actual_page_and_size(self):
        def description(page: int, symbol: str, has_more: bool) -> FakeResponse:
            return FakeResponse({
                "code": 0,
                "message": "success",
                "data": [{"symbol": symbol, "inception_date": "2020-01-02", "tracking_index": "offline", "supports_t0": True}],
                "metadata": {"pagination": {"page": page, "page_size": 1, "pages": 2, "total": 2, "returned": 1, "has_more": has_more}},
            })

        session = FakeSession([description(1, "510300.XSHG", True), description(2, "159915.XSHE", False)])
        client = FtShareClient(self.etf_raw, session=session)
        record = client.fetch("etf_description", "ft_v2_etf_description_all", {"page": 1, "page_size": 1}, all_pages=True)
        self.assertEqual([call["params"]["page"] for call in session.calls], [1, 2])
        self.assertEqual([call["params"]["page_size"] for call in session.calls], [1, 1])
        self.assertEqual([row["symbol"] for row in record["response"]["data"]], ["510300.XSHG", "159915.XSHE"])
        self.assertTrue(all("offset" not in call["params"] and "limit" not in call["params"] for call in session.calls))

    def test_error_or_unrecognized_or_incomplete_batch_never_writes_cache(self):
        args = {
            "symbols": ["510300.SH", "159915.SZ"],
            "interval_unit": "day",
            "since_ts_millis": timestamp(day(20260101), 0),
            "until_ts_millis": timestamp(day(20260101), 0) + DAY_MS - 1,
        }
        for response in (
            FakeResponse({"code": 500, "message": "offline error", "data": None}),
            ok({"code": 0, "data": {"unexpected": []}}),
            ok({"code": 0, "data": []}),
        ):
            with self.subTest(response=response._payload):
                client = FtShareClient(self.etf_raw, session=FakeSession([response]))
                with self.assertRaises(MCPError):
                    client.fetch("etf_day_batch_000", "ft_v2_etf_candlesticks_batch", args)
                self.assertEqual(list(self.etf_raw.glob("*.json")), [])

    def test_incomplete_nav_share_factor_fields_and_cached_being_corrupt_are_failures(self):
        cases = (
            ("ft_v1_etf_adjust_factor", "records", {"trade_date": 20260101}, {"symbol": "510300.SH"}),
            ("ft_v2_etf_net_value", "items", {"trade_code": "510300.OF", "publish_date": 20260102, "nav_date": 20260101}, {"etf_code": "510300.SH"}),
            ("ft_v2_etf_share", "items", {"statistics_period": "日", "trade_date": 20260101}, {"etf_code": "510300.SH"}),
        )
        for tool, source, row, args in cases:
            with self.subTest(tool=tool):
                payload = ok({"code": 0, "data": {"pageNum": 1, "pageSize": 1, "pages": 1, "total": 1, source: [row]}})
                client = FtShareClient(self.etf_raw, session=FakeSession([payload]))
                with self.assertRaises(MCPError):
                    client.fetch(tool, tool, {**args, "start_date": 20260101, "end_date": 20260101, "page_size": 1}, all_pages=True)
                self.assertEqual(list(self.etf_raw.glob("*.json")), [])

        self.gather(["SH510300"], minute_start=None, minute_end=None)
        path = next(self.etf_raw.glob("etf_day_batch_*.json"))
        record = json.loads(path.read_text(encoding="utf-8"))
        record["response"]["data"][0]["items"][0].pop("ts_millis")
        path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(MCPError):
            self.client.gather_etf(["SH510300"], "20260101", "20260103")

    def test_forward_bar_gap_and_unknown_security_fail_instead_of_returning_partial_universe(self):
        self.fixture.forward_missing_bar = True
        with self.assertRaisesRegex(MCPError, "forward bars"):
            self.gather(["SH510300"], minute_start=None, minute_end=None)
        self.assertFalse(any(event["kind"].startswith("etf_factor_") for event in self.client.events))

        self.fixture.description_symbols = ["510000.SH"]
        with self.assertRaisesRegex(MCPError, "requested universe"):
            self.client.gather_etf(["159915.SZ"], "20260101", "20260103")
        self.assertFalse(any(call["url"].endswith("etf-candlesticks/batch") and call["params"]["symbols"] == "159915.SZ" for call in self.calls))

    def test_invalid_arguments_fail_before_any_data_request(self):
        for args, options in (
            ([], {}),
            (["SH510300", "510300.XSHG"], {}),
            (["510300"], {}),
            (["SH510300"], {"minute_start": "20260101"}),
            (["SH510300"], {"minute_start": "20260103", "minute_end": "20260101"}),
        ):
            with self.subTest(args=args, options=options):
                with self.assertRaises(ValueError):
                    self.client.gather_etf(args, "20260101", "20260103", **options)
        with self.assertRaises(ValueError):
            self.client.gather_etf(["SH510300"], "20260103", "20260101")
        with self.assertRaises(ValueError):
            self.client.gather_etf(["SH510300"], "20250101", "20260201")
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
