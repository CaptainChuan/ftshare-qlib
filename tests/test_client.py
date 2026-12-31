from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from ftshare.endpoints import ENDPOINTS
from ftshare_qlib.client import FtShareClient, MCPError, date_of, day_str, ms, sdk_base_url


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload or {})
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses=None, default=None):
        self.responses = list(responses or [])
        self.default = default
        self.calls = []

    def _next(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        response = self.responses.pop(0) if self.responses else self.default
        if response is None:
            raise AssertionError("FakeSession has no response")
        return response() if callable(response) else response

    def get(self, url, **kwargs):
        return self._next("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self._next("POST", url, **kwargs)


def ok(payload=None):
    return FakeResponse(payload or {"code": 0, "message": "success", "data": []})


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self.tmp.name)
        self._old_key = os.environ.get("FTSHARE_API_KEY")

    def tearDown(self):
        if self._old_key is None:
            os.environ.pop("FTSHARE_API_KEY", None)
        else:
            os.environ["FTSHARE_API_KEY"] = self._old_key
        self.tmp.cleanup()

    def test_sdk_registry_path_raw_header_and_response_shape(self):
        secret = "ftshare_sk_test_only"
        os.environ["FTSHARE_API_KEY"] = secret
        session = FakeSession(
            [
                ok(
                    {
                        "code": 0,
                        "message": "success",
                        "data": {"records": [{"trade_date": "20260102", "adj_factor": 1.0}]},
                    }
                )
            ]
        )
        client = FtShareClient(self.raw_dir, session=session)

        self.assertEqual(ENDPOINTS["stock_adjust_factor"].path, "api/v1/market/data/stock-adjust-factor")
        self.assertTrue({"symbol", "trade_date", "start_date", "end_date", "page", "page_size"}.issubset(ENDPOINTS["stock_adjust_factor"].params))
        record = client.fetch(
            "factor_SH600519",
            "ft_v1_stock_adjust_factor",
            {"symbol": "600519.SH", "start_date": "20260101", "end_date": "20260102", "page_size": 2000},
        )

        call = session.calls[0]
        self.assertEqual(call["url"], sdk_base_url() + "api/v1/market/data/stock-adjust-factor")
        self.assertEqual(
            call["params"],
            {"symbol": "600519.SH", "start_date": "20260101", "end_date": "20260102", "page": 1, "page_size": 50},
        )
        self.assertEqual(call["headers"]["FTSHARE_API_KEY"], secret)
        self.assertNotIn("Authorization", call["headers"])
        self.assertNotIn("Bearer", json.dumps(call["headers"]))
        self.assertEqual(record["response"]["data"]["records"][0]["adj_factor"], 1.0)
        self.assertNotIn(secret.encode(), b"".join(path.read_bytes() for path in self.raw_dir.glob("*.json")))

    def test_cache_hit_and_parameter_change_use_distinct_files(self):
        session = FakeSession([ok({"code": 0, "data": [{"id": 1}]}), ok({"code": 0, "data": [{"id": 2}]})])
        client = FtShareClient(self.raw_dir, session=session)
        args = {"symbol": "600519.SH", "start_date": "20260101", "end_date": "20260102"}

        first = client.fetch("factor_SH600519", "ft_v1_stock_adjust_factor", args)
        cached = client.fetch("factor_SH600519", "ft_v1_stock_adjust_factor", args)
        changed = client.fetch("factor_SH600519", "ft_v1_stock_adjust_factor", {**args, "end_date": "20260103"})

        self.assertEqual(len(session.calls), 2)
        self.assertEqual(first["response"]["data"], cached["response"]["data"])
        self.assertEqual(changed["response"]["data"], [{"id": 2}])
        self.assertEqual(len(list(self.raw_dir.glob("factor_SH600519__*.json"))), 2)
        self.assertTrue(any(event["cached"] for event in client.events))

    def test_all_pages_collects_records_and_translates_factor_pagination(self):
        session = FakeSession(
            [
                ok({"code": 0, "data": {"pageNum": 1, "pageSize": 2, "pages": 2, "total": 3, "records": [{"id": 1}, {"id": 2}]}}),
                ok({"code": 0, "data": {"pageNum": 2, "pageSize": 2, "pages": 2, "total": 3, "records": [{"id": 3}]}}),
            ]
        )
        client = FtShareClient(self.raw_dir, session=session)
        record = client.fetch(
            "factor_SH600519",
            "ft_v1_stock_adjust_factor",
            {"symbol": "SH600519", "start_date": "20260101", "end_date": "20260103", "page_size": 2},
            all_pages=True,
        )

        self.assertEqual([row["id"] for row in record["response"]["data"]["records"]], [1, 2, 3])
        self.assertEqual(session.calls[0]["params"]["page"], 1)
        self.assertEqual(session.calls[1]["params"]["page"], 2)
        self.assertEqual(session.calls[1]["params"]["page_size"], 2)

    def test_factor_pagination_uses_server_page_size_not_requested_limit(self):
        first_page = [{"id": i} for i in range(50)]
        session = FakeSession([
            ok({"code": 0, "data": {"pageNum": 1, "pageSize": 50, "pages": 2, "total": 51, "records": first_page}}),
            ok({"code": 0, "data": {"pageNum": 2, "pageSize": 50, "pages": 2, "total": 51, "records": [{"id": 51}]}}),
        ])
        client = FtShareClient(self.raw_dir, session=session)
        record = client.fetch("factor_SH600519", "ft_v1_stock_adjust_factor", {"symbol": "600519.SH", "page_size": 2000}, all_pages=True)
        self.assertEqual(session.calls[1]["params"]["page"], 2)
        self.assertEqual(session.calls[1]["params"]["page_size"], 50)
        self.assertEqual(len(record["response"]["data"]["records"]), 51)
        self.assertNotIn("_server_page_size", json.dumps(record["request"]))

    def test_api_error_does_not_write_cache(self):
        session = FakeSession([FakeResponse({"code": 400, "message": "bad request", "data": []})])
        client = FtShareClient(self.raw_dir, session=session)

        with self.assertRaises(MCPError):
            client.fetch("bad", "ft_v1_stock_adjust_factor", {"symbol": "600519.SH"})

        self.assertEqual(list(self.raw_dir.glob("*.json")), [])

    def test_gather_splits_daily_batches_at_twenty_and_writes_expected_kinds(self):
        universe = [f"SH{600000 + i:06d}" for i in range(21)]
        session = FakeSession(default=ok({"code": 0, "message": "success", "data": []}))
        client = FtShareClient(self.raw_dir, session=session, workers=1)

        result = client.gather(universe, "20260101", "20260103")

        posts = [call for call in session.calls if call["method"] == "GET" and call["url"].endswith("/api/v2/market/data/stock-candlesticks/batch")]
        self.assertEqual(len(posts), 2)
        self.assertTrue(all(len(call["params"]["symbols"].split(",")) <= 20 for call in posts))
        self.assertEqual(len(list(self.raw_dir.glob("day_batch_*.json"))), 2)
        self.assertEqual(len(list(self.raw_dir.glob("factor_SH*.json"))), 21)
        self.assertTrue(result["events"])

    def test_optional_forward_sample_is_limited_to_three(self):
        session = FakeSession(default=ok({"code": 0, "message": "success", "data": []}))
        client = FtShareClient(self.raw_dir, session=session, workers=1)
        client.gather(
            ["SH600519"],
            "20260101",
            "20260103",
            forward_samples=["SH600519", "SZ000001", "SH600000", "SZ000002"],
        )

        forward = [call for call in session.calls if call["method"] == "GET" and call["url"].endswith("/api/v2/market/data/stock-candlesticks/batch") and call["params"].get("adjust_kind") == "forward"]
        self.assertEqual(len(forward), 1)
        self.assertEqual(forward[0]["params"]["symbols"], "600519.SH,000001.SZ,600000.SH")
        self.assertTrue(list(self.raw_dir.glob("forward_batch_001__*.json")))

    def test_date_helpers_use_beijing_timezone(self):
        value = ms("2026-01-02")
        self.assertEqual(day_str("2026-01-02"), "20260102")
        self.assertEqual(date_of(value).isoformat(), "2026-01-02")

    def test_default_base_url_comes_from_public_sdk_and_explicit_override_is_honored(self):
        session = FakeSession([ok({"code": 0, "data": []})])
        client = FtShareClient(self.raw_dir, session=session)
        client.fetch("calendar", "ft_v1_time_trading_calendar", {"market": "cn", "start_date": 20260101, "end_date": 20260102})
        self.assertEqual(session.calls[0]["url"], sdk_base_url() + "api/v1/market/data/time/trading-calendar")
        self.assertNotEqual(session.calls[0]["url"].split("/api/")[0], "https://market.ft.tech/gateway")

        explicit_session = FakeSession([ok({"code": 0, "data": []})])
        explicit = FtShareClient(self.raw_dir / "explicit", endpoint="https://trusted.example/gateway", session=explicit_session)
        explicit.fetch("calendar", "ft_v1_time_trading_calendar", {"market": "cn", "start_date": 20260101, "end_date": 20260102})
        self.assertEqual(explicit_session.calls[0]["url"], "https://trusted.example/gateway/api/v1/market/data/time/trading-calendar")

    def test_batch_symbols_match_public_sdk_csv_serialization(self):
        from ftshare.client import FtshareClient as PublicFtshareClient

        sdk_session = FakeSession([ok({"code": 0, "data": []})])
        PublicFtshareClient(session=sdk_session).stock_candlesticks_batch(
            symbols=["600519.SH", "000001.SZ"], interval_unit="day", adjust_kind="none", raw=True
        )
        self.assertEqual(sdk_session.calls[0]["params"]["symbols"], "600519.SH,000001.SZ")

        adapter_session = FakeSession([ok({"code": 0, "data": []})])
        client = FtShareClient(self.raw_dir, session=adapter_session)
        client.fetch(
            "day_batch_000",
            "ft_v2_stock_candlesticks_batch",
            {"symbols": ["SH600519", "SZ000001"], "interval_unit": "day", "adjust_kind": "none"},
        )
        self.assertEqual(adapter_session.calls[0]["params"]["symbols"], "600519.SH,000001.SZ")

    def test_sdk_error_body_and_key_never_leak(self):
        secret = "ftshare_sk_test_only"
        os.environ["FTSHARE_API_KEY"] = secret
        for response in (
            FakeResponse(status_code=500, text=json.dumps({"body": f"private {secret}"})),
            FakeResponse({"code": 500, "message": f"private {secret}", "data": None}),
        ):
            with self.subTest(status=response.status_code):
                client = FtShareClient(self.raw_dir, session=FakeSession([response]))
                with self.assertRaises(MCPError) as caught:
                    client.fetch("calendar", "ft_v1_time_trading_calendar", {"market": "cn", "start_date": 20260101, "end_date": 20260102})
                message = str(caught.exception)
                self.assertNotIn(secret, message)
                self.assertNotIn("private", message)
                self.assertIsNone(caught.exception.__cause__)
                self.assertEqual(list(self.raw_dir.glob("*.json")), [])


if __name__ == "__main__":
    unittest.main()
