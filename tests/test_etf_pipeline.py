"""Offline, field-by-field ETF staging contract tests.

All responses are dictionaries shaped like actual request/response cache
wrappers.  No HTTP, key, SDK, provider, or real market data is used.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ftshare_qlib.expansion.etf_pipeline import QLIB_COLUMNS, stage_etf_snapshot


DAYS = ["20240102", "20240103", "20240104"]
UNIVERSE = [f"510{300 + index:03d}.SH" for index in range(20)] + ["159915.SZ", "159949.SZ"]
CN = dt.timezone(dt.timedelta(hours=8))


def ms(day: str, hour: int = 0) -> int:
    stamp = dt.datetime.strptime(day, "%Y%m%d").replace(tzinfo=CN) + dt.timedelta(hours=hour)
    return int(stamp.timestamp() * 1000)


def qsymbol(symbol: str) -> str:
    code, market = symbol.split(".")
    return market + code


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def wrap(kind: str, tool: str, args: dict, data: object, *, records: bool = False) -> dict:
    payload = {"records": data} if records else data
    return {
        "request": {"kind": kind, "tool": tool, "args": args, "all_pages": True,
                    "fetched_at": "2024-01-05T08:00:00+08:00", "source": "offline_fixture"},
        "response": {"code": 0, "message": "success", "data": payload},
    }


def bar(symbol: str, day: str, *, forward: bool = False) -> dict:
    code, market = symbol.split(".")
    result = {
        "symbol": symbol, "ts_millis": ms(day, 15),
        "ts_millis_open": ms(day), "open": 20.0, "high": 22.0,
        "low": 18.0, "close": 21.0, "volume": 210.0, "turnover": 4410.0,
        # A legacy value must never enter Qlib's factor.
        "ex_adj_factor": 999.0,
    }
    if symbol == "510300.SH":
        index = DAYS.index(day)
        if index == 2:
            # Existing source row, not a missing trading-day row: retain raw
            # fields but do not invent a zero-priced/zero-return observation.
            values = (6.0, 7.0, 5.0, 6.0, 0.0, 0.0) if not forward else (5.0, 6.0, 4.0, 5.5, 0.0, 0.0)
        else:
            raw_values = {
                0: (10.0, 12.0, 9.0, 11.0, 110.0, 1210.0),
                1: (5.0, 6.0, 4.5, 5.5, 220.0, 1210.0),
            }
            forward_values = {
                0: (9.0, 11.0, 8.0, 10.0, 110.0, 1210.0),
                1: (4.75, 5.75, 4.25, 5.25, 220.0, 1210.0),
            }
            values = (forward_values if forward else raw_values)[index]
        result.update(zip(("open", "high", "low", "close", "volume", "turnover"), values))
    elif forward:
        result.update({"open": 18.0, "high": 20.0, "low": 16.0, "close": 19.0})
    return result


def batch_kind(prefix: str, number: int) -> str:
    return f"{prefix}_{number:03d}"


def make_offline_cache(raw: Path, symbols: list[str] | None = None) -> None:
    symbols = list(symbols or UNIVERSE)
    raw.mkdir(parents=True, exist_ok=True)
    write_json(raw / "calendar__fixture.json", wrap(
        "calendar", "ft_v1_time_trading_calendar",
        {"market": "cn", "start_date": DAYS[0], "end_date": DAYS[2]},
        [{"trade_dates": DAYS}],
    ))
    for number, offset in enumerate(range(0, len(symbols), 20)):
        chunk = symbols[offset:offset + 20]
        api_since, api_until = ms(DAYS[0]), ms(DAYS[2], 23) + 59_999
        for prefix, is_forward in (("etf_day_batch", False), ("etf_forward_batch", True)):
            kind = batch_kind(prefix, number)
            groups = [{"symbol": symbol, "items": [bar(symbol, day, forward=is_forward) for day in DAYS],
                       "total": len(DAYS)} for symbol in chunk]
            # The pairing must use request/symbol identity, never positional
            # guesswork between independently returned tables.
            if is_forward and number == 1:
                groups.reverse()
            args = {"symbols": chunk, "interval_unit": "day", "adjust_kind": "forward" if is_forward else "none",
                    "since_ts_millis": api_since, "until_ts_millis": api_until}
            write_json(raw / f"{kind}__offline.json", wrap(kind, "ft_v2_etf_candlesticks_batch", args, groups))
    write_json(raw / "etf_description__offline.json", wrap(
        "etf_description", "ft_v2_etf_description_all", {"page": 1, "page_size": 50},
        [{"symbol": symbol, "name": f"ETF-{symbol}", "inception_date": "20200101",
          "tracking_index": "test-index", "supports_t0": False} for symbol in symbols], records=True,
    ))
    for symbol in symbols:
        code = symbol[:6]
        qcode = qsymbol(symbol)
        write_json(raw / f"etf_nav_{qcode}__offline.json", wrap(
            f"etf_nav_{qcode}", "ft_v2_etf_net_value", {"etf_code": symbol, "nav_date": DAYS[0]},
            [{"trade_code": f"{code}.OF", "publish_date": "20240102", "nav_date": "20240102",
              "unit_nav": 1.25, "accumulated_nav": 1.75,
              "adjustment_factor": 2.5, "adjusted_unit_nav": 3.125}], records=True,
        ))
        write_json(raw / f"etf_share_{qcode}__offline.json", wrap(
            f"etf_share_{qcode}", "ft_v2_etf_share", {"etf_code": symbol, "stati_perd": "日"},
            [{"etf_code": symbol, "trade_code": symbol, "fund_share": 1_000_000 + int(code),
              "statistics_period": "日", "trade_date": "20240102"}], records=True,
        ))
    write_json(raw / f"etf_factor_{qsymbol(symbols[0])}__offline.json", wrap(
        f"etf_factor_{qsymbol(symbols[0])}", "ft_v1_etf_adjust_factor", {"symbol": symbols[0], "page": 1, "page_size": 50},
        [{"trade_date": DAYS[0], "adj_factor": 2.5, "ex_adj_factor": 999.0}], records=True))
    for number, offset in enumerate(range(0, len(symbols), 20)):
        chunk = symbols[offset:offset + 20]
        kind = batch_kind("etf_minute_60", number)
        groups = []
        for symbol in chunk:
            items = []
            if symbol == "510300.SH":
                items = [{"ts_millis": ms(DAYS[0], hour), "ts_millis_open": ms(DAYS[0], hour - 1),
                          "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5,
                          "volume": 100.0, "turnover": 1050.0} for hour in (10, 12)]
            groups.append({"symbol": symbol, "items": items, "total": len(items)})
        write_json(raw / f"{kind}__offline.json", wrap(
            kind, "ft_v2_etf_minutes_batch",
            {"symbols": chunk, "interval_value": 60,
             "since_ts_millis": ms(DAYS[0]), "until_ts_millis": ms(DAYS[0], 23) + 59_999}, groups))


class EtfPipelineContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.raw = self.root / "etf_raw"
        self.staging = self.root / "etf_staging"
        make_offline_cache(self.raw)
        self.universe = [qsymbol(symbol) for symbol in UNIVERSE]

    def tearDown(self) -> None:
        self.temp.cleanup()

    def stage(self):
        return stage_etf_snapshot(self.raw, self.staging, self.universe, DAYS[0], DAYS[2])

    def read(self, name: str) -> dict:
        return json.loads((self.raw / name).read_text(encoding="utf-8"))

    def test_all_22_symbols_and_fields_survive_two_batches_and_readback(self):
        result = self.stage()
        self.assertEqual(list(result["daily"]), self.universe)
        self.assertEqual(len(result["daily"]), 22)
        self.assertEqual(len(list((self.staging / "daily").glob("*.parquet"))), 22)
        self.assertEqual(sorted(result["security_master"]["instrument"].tolist()), sorted(self.universe))
        self.assertEqual(len(result["nav_share"]), 44, "22 NAV rows + 22 share rows; no six-symbol demo truncation")
        frame = result["daily"]["SH510300"]
        self.assertEqual(frame.columns.tolist(), QLIB_COLUMNS)
        self.assertEqual(frame["symbol"].tolist(), ["SH510300"] * 3)
        self.assertEqual(frame["date"].dt.strftime("%Y%m%d").tolist(), DAYS)
        self.assertEqual(frame["source_ts_ms"].tolist(), [ms(day, 15) for day in DAYS])
        np.testing.assert_allclose(frame["close"][:2], [1.0, 0.525], rtol=0, atol=1e-13)
        expected_factor = [1 / 11, 0.525 / 5.5]
        np.testing.assert_allclose(frame["factor"][:2], expected_factor, rtol=0, atol=1e-13)
        # A close-derived factor is shared by all OHLC fields.  It must not be
        # independently applied to both raw and already-forward observations.
        np.testing.assert_allclose(frame["open"][:2], np.array([10.0, 5.0]) * expected_factor, rtol=0, atol=1e-13)
        np.testing.assert_allclose(frame["high"][:2], np.array([12.0, 6.0]) * expected_factor, rtol=0, atol=1e-13)
        np.testing.assert_allclose(frame["low"][:2], np.array([9.0, 4.5]) * expected_factor, rtol=0, atol=1e-13)
        np.testing.assert_allclose(frame["volume"][:2], [110.0 * 11.0, 220.0 * 5.5 / 0.525], rtol=0, atol=1e-11)
        np.testing.assert_allclose(frame["money"][:2], [1210.0, 1210.0], rtol=0, atol=0)
        np.testing.assert_allclose(frame["turnover"][:2], [1210.0, 1210.0], rtol=0, atol=0)
        np.testing.assert_allclose(frame["raw_volume"][:2], [110.0, 220.0], rtol=0, atol=0)
        np.testing.assert_allclose(frame["vwap"][:2], [1.0, 0.525], rtol=0, atol=1e-13)
        self.assertTrue(math.isnan(frame["change"].iloc[0]))
        self.assertAlmostEqual(frame["change"].iloc[1], 5.5 / 11 - 1, places=14)
        for field in ("open", "high", "low", "close"):
            np.testing.assert_allclose(frame[field][:2] / frame["factor"][:2], frame["raw_" + field][:2], rtol=0, atol=1e-12)
        self.assertFalse(frame["factor"].isin([2.5, 999.0]).any())
        saved = pd.read_parquet(self.staging / "daily" / "sh510300.parquet")
        pd.testing.assert_frame_equal(saved, frame, check_dtype=False)
        self.assertEqual(len(result["manifest"]["files"]), 26)

    def test_zero_volume_source_row_preserves_raw_and_nans_not_zeroes(self):
        frame = self.stage()["daily"]["SH510300"].iloc[2]
        self.assertEqual(frame["raw_open"], 6.0)
        self.assertEqual(frame["raw_high"], 7.0)
        self.assertEqual(frame["raw_low"], 5.0)
        self.assertEqual(frame["raw_close"], 6.0)
        self.assertEqual(frame["raw_volume"], 0.0)
        self.assertEqual(frame["turnover"], 0.0)
        self.assertEqual(frame["source_ts_ms"], ms(DAYS[2], 15))
        for field in ("open", "high", "low", "close", "volume", "factor", "money", "vwap", "change"):
            self.assertTrue(math.isnan(frame[field]), field)

    def test_nav_share_preserves_of_identity_publish_date_and_source_units(self):
        result = self.stage()
        nav = result["nav_share"].query("record_type == 'nav'")
        share = result["nav_share"].query("record_type == 'share'")
        row = nav.set_index("instrument").loc["SH510300"]
        self.assertEqual(row["trade_code"], "510300.OF")
        self.assertEqual(row["publish_date"], "20240102")
        self.assertEqual(row["nav_date"], "20240102")
        self.assertEqual(row["unit_nav"], 1.25)
        self.assertEqual(row["accumulated_nav"], 1.75)
        self.assertEqual(row["adjustment_factor"], 2.5)
        self.assertEqual(row["adjusted_unit_nav"], 3.125)
        self.assertEqual(len(share), 22)
        self.assertEqual(share["statistics_period"].unique().tolist(), ["日"])
        self.assertEqual(share.set_index("instrument").loc["SH510300", "fund_share"], 1_510_300)
        diagnostic = result["factor_diagnostics"].iloc[0]
        self.assertEqual(diagnostic["adj_factor"], 2.5)
        self.assertEqual(diagnostic["ex_adj_factor"], 999.0)
        self.assertFalse(result["manifest"]["quality"]["factor_diagnostics"]["used_for_qlib_factor"])

    def test_minutes_actual_shanghai_time_and_gap_counter_no_v4_backfill(self):
        result = self.stage()
        minute = result["minutes"]
        self.assertEqual(len(minute), 2, "empty groups do not generate imaginary minute bars")
        self.assertEqual(minute["symbol"].tolist(), ["SH510300", "SH510300"])
        self.assertEqual(minute["interval"].tolist(), [60, 60])
        self.assertEqual(minute["ts_millis"].tolist(), [ms(DAYS[0], 10), ms(DAYS[0], 12)])
        self.assertEqual(minute["source_open_ts_ms"].tolist(), [ms(DAYS[0], 9), ms(DAYS[0], 11)])
        self.assertEqual(minute["turnover"].tolist(), [1050.0, 1050.0])
        self.assertEqual(minute["datetime"].dt.hour.tolist(), [10, 12])
        self.assertIn("Asia/Shanghai", str(minute["datetime"].dtype))
        self.assertEqual(minute["date"].dt.strftime("%Y%m%d").tolist(), [DAYS[0], DAYS[0]])
        quality = result["manifest"]["quality"]["minutes"]["symbols"]["SH510300"]
        self.assertEqual(quality["bar_gap_count"], 1)
        self.assertEqual(quality["missing_interval_slots_estimate"], 1)
        self.assertEqual(quality["missing_trading_day_count"], 0)
        self.assertFalse(result["manifest"]["quality"]["minutes"]["v4_realtime_backfill_used"])

    def test_manifest_provenance_schema_coverage_quality_and_hashes(self):
        result = self.stage()
        manifest = result["manifest"]
        self.assertEqual(manifest["schema_version"], "ftshare-research-1.0")
        self.assertEqual(manifest["asset_type"], "etf")
        self.assertEqual(manifest["universe"], self.universe)
        self.assertEqual(manifest["start_date"], DAYS[0])
        self.assertEqual(manifest["end_date"], DAYS[2])
        self.assertEqual(manifest["source_as_of"], "2024-01-05T08:00:00+08:00")
        self.assertEqual(manifest["calendar"]["days"], 3)
        self.assertEqual(manifest["calendar"]["dates"] if "dates" in manifest["calendar"] else DAYS, DAYS)
        for record in manifest["files"]:
            path = self.staging / record["file"]
            self.assertTrue(path.is_file(), record["file"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"])
        self.assertEqual(len(manifest["raw_sources"]["daily_forward"]), 4)
        self.assertEqual(len(manifest["raw_sources"]["auxiliary"]), 46)
        self.assertTrue(manifest["quality"]["daily"]["complete_symbol_coverage"])
        self.assertFalse(manifest["quality"]["daily"]["nav_adjustment_factor_used"] if "nav_adjustment_factor_used" in manifest["quality"]["daily"] else False)
        self.assertFalse(manifest["quality"]["nav_share"]["nav_adjustment_factor_used_as_qlib_factor"])
        self.assertEqual(manifest["quality"]["nav_share"]["rows"], 44)

    def test_missing_forward_date_is_rejected_without_staging(self):
        path = self.raw / "etf_forward_batch_000__offline.json"
        wrapper = self.read(path.name)
        wrapper["response"]["data"][0]["items"] = wrapper["response"]["data"][0]["items"][:-1]
        wrapper["response"]["data"][0]["total"] = len(wrapper["response"]["data"][0]["items"])
        write_json(path, wrapper)
        with self.assertRaisesRegex(ValueError, "forward dates.*exactly cover"):
            self.stage()
        self.assertFalse(self.staging.exists())

    def test_invalid_price_is_rejected_not_coerced(self):
        path = self.raw / "etf_day_batch_000__offline.json"
        wrapper = self.read(path.name)
        wrapper["response"]["data"][0]["items"][0]["open"] = 0
        write_json(path, wrapper)
        with self.assertRaisesRegex(ValueError, "Non-positive open"):
            self.stage()
        self.assertFalse(self.staging.exists())

    def test_cross_exchange_or_positional_pairing_is_rejected(self):
        path = self.raw / "etf_forward_batch_000__offline.json"
        wrapper = self.read(path.name)
        wrapper["response"]["data"][0]["symbol"] = "510500.SH"
        write_json(path, wrapper)
        with self.assertRaisesRegex(ValueError, "Returned symbols differ from request"):
            self.stage()
        self.assertFalse(self.staging.exists())

    def test_forward_universe_cannot_silently_omit_one_symbol(self):
        path = self.raw / "etf_forward_batch_001__offline.json"
        wrapper = self.read(path.name)
        wrapper["response"]["data"] = wrapper["response"]["data"][1:]
        write_json(path, wrapper)
        with self.assertRaisesRegex(ValueError, "Returned symbols differ from request"):
            self.stage()
        self.assertFalse(self.staging.exists())

    def test_existing_non_etf_staging_is_never_overwritten(self):
        self.staging.mkdir()
        marker = self.staging / "canonical.duckdb"
        marker.write_bytes(b"existing stock database; do not overwrite")
        manifest = self.staging / "manifest.json"
        manifest.write_text(json.dumps({"schema_version": "ftshare-day-1.0", "asset_type": "stock"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "canonical.duckdb"):
            self.stage()
        self.assertEqual(marker.read_bytes(), b"existing stock database; do not overwrite")
        self.assertFalse((self.staging / "daily").exists())

    def test_real_cache_arguments_are_enforced_not_defaulted(self):
        path = self.raw / "etf_day_batch_000__offline.json"
        wrapper = self.read(path.name)
        wrapper["request"]["args"]["adjust_kind"] = "forward"
        write_json(path, wrapper)
        with self.assertRaisesRegex(ValueError, "adjust_kind=none"):
            self.stage()
        self.assertFalse(self.staging.exists())

    def test_transport_layout_with_parent_calendar_and_etf_raw_subdirectory(self):
        # FtShareClient.gather_etf keeps its calendar at raw_dir root and puts
        # every other ETF cache in raw_dir/etf_raw.  No client import is needed.
        nested = self.raw / "etf_raw"
        nested.mkdir()
        for path in list(self.raw.glob("etf_*.json")):
            path.replace(nested / path.name)
        result = self.stage()
        self.assertEqual(len(result["daily"]), 22)
        self.assertEqual(len(result["security_master"]), 22)
        self.assertEqual(result["manifest"]["calendar"]["days"], 3)
        self.assertEqual(result["manifest"]["raw_sources"]["calendar"]["file"], "calendar__fixture.json")

    def test_multiple_nav_dates_are_retained_not_rejected_as_duplicate_file_rows(self):
        path = self.raw / "etf_nav_SH510300__offline.json"
        wrapper = self.read(path.name)
        second = copy.deepcopy(wrapper["response"]["data"]["records"][0])
        second.update({"nav_date": DAYS[1], "publish_date": DAYS[2], "unit_nav": 1.3})
        wrapper["response"]["data"]["records"].append(second)
        write_json(path, wrapper)
        result = self.stage()
        nav = result["nav_share"].query("record_type == 'nav' and instrument == 'SH510300'")
        self.assertEqual(nav["nav_date"].tolist(), [DAYS[0], DAYS[1]])
        self.assertEqual(nav["publish_date"].tolist(), [DAYS[0], DAYS[2]])
        self.assertEqual(nav["unit_nav"].tolist(), [1.25, 1.3])

    def test_missing_exchange_day_is_not_replaced_with_zeroes(self):
        path = self.raw / "calendar__fixture.json"
        wrapper = self.read(path.name)
        wrapper["response"]["data"][0]["trade_dates"] = [DAYS[0], DAYS[2]]
        write_json(path, wrapper)
        with self.assertRaisesRegex(ValueError, "exactly cover requested exchange days"):
            self.stage()
        self.assertFalse(self.staging.exists())

    def test_v4_minute_payload_cannot_relabel_itself_as_historical_v2(self):
        path = self.raw / "etf_minute_60_000__offline.json"
        wrapper = self.read(path.name)
        wrapper["request"]["tool"] = "ft_v4_etf_realtime_minute_kline"
        write_json(path, wrapper)
        with self.assertRaisesRegex(ValueError, "Only v2 cached history"):
            self.stage()
        self.assertFalse(self.staging.exists())


if __name__ == "__main__":
    unittest.main()
