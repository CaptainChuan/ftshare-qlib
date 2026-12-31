"""Fix NAV pagination when total_pages exists but the current page is absent."""
from pathlib import Path

import pytest

from ftshare_qlib.client import FtShareClient, MCPError


class FakeNavSDK:
    def __init__(self, repeat=False):
        self.calls = []
        self.repeat = repeat

    def get(self, path, *, raw=True, **kwargs):
        self.calls.append(kwargs["page"])
        if kwargs["page"] > 2:
            raise AssertionError("Pagination did not stop at the declared last page")
        base = {"trade_code": "510300.OF", "publish_date": 20261230, "nav_date": 20261229, "unit_nav": "1.0", "accumulated_nav": "1.8"}
        rows = [{"key": key, **base, "nav_date": date} for key, date in enumerate([20261229, 20261228, 20261225])]
        if self.repeat:
            rows = [rows[0], rows[0], rows[0]]
        subset = rows[:2] if kwargs["page"] == 1 else rows[2:]
        return {"code": 200, "message": "success", "data": {"items": subset, "total_items": len(rows), "total_pages": 2}}


def test_missing_current_page_uses_requested_page_counter(tmp_path):
    sdk = FakeNavSDK()
    client = FtShareClient(tmp_path, sdk_client=sdk)
    args = {"etf_code": "510300.SH", "start_date": "20251230", "end_date": "20261230", "page_size": 50}
    wrapper = client.fetch("etf_nav_SH510300", "ft_v2_etf_net_value", args, all_pages=True)
    assert sdk.calls == [1, 2]
    assert [row["key"] for row in wrapper["response"]["data"]["items"]] == [0, 1, 2]
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_duplicate_page_is_rejected_without_cache(tmp_path):
    sdk = FakeNavSDK(repeat=True)
    client = FtShareClient(tmp_path, sdk_client=sdk)
    args = {"etf_code": "510300.SH", "start_date": "20251230", "end_date": "20261230", "page_size": 50}
    with pytest.raises(MCPError, match="duplicate source records"):
        client.fetch("etf_nav_SH510300", "ft_v2_etf_net_value", args, all_pages=True)
    assert sdk.calls == [1, 2]
    assert not list(tmp_path.glob("*.json"))
