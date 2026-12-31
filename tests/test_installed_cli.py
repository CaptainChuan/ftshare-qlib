"""Installed-state mock tests for the public CLI and workspace isolation.

These tests use the wheel-installed package and the public ``ftshare==1.0.25``
SDK.  All HTTP traffic is intercepted in-process; no real market API is called
and no real credential is used.
"""
from __future__ import annotations

import importlib.metadata
import importlib.resources
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import requests

import ftshare
import ftshare_qlib
from ftshare.client import FtshareClient as PublicFtshareClient
from ftshare_qlib.cli import main
from ftshare_qlib.client import sdk_base_url
from ftshare_qlib.io import scan_secret
from ftshare_qlib.pipeline import get_pinned_script_dir
from test_normalize import bar_rows, factor_rows

REPO = Path(__file__).resolve().parents[1]
SECRET = "offline-test-token-not-a-credential"


def _source_tree(root: Path) -> dict[str, tuple[int, int]]:
    result = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part == "__pycache__" or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_file():
            result[str(relative)] = (path.stat().st_size, path.stat().st_mtime_ns)
    return result


class FakeHTTPResponse:
    def __init__(self, payload: dict):
        self.status_code = 200
        self._payload = payload
        self.text = json.dumps(payload)
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._payload


def _fake_get(calls: list[dict]):
    def get(self, url, params=None, timeout=None, headers=None, **kwargs):
        calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        suffix = url.removeprefix(sdk_base_url())
        if suffix == "api/v1/market/data/time/trading-calendar":
            return FakeHTTPResponse({"code": 0, "message": "success", "data": [{"trade_dates": ["20240102", "20240103", "20240106"]}]})
        if suffix in {"api/v2/market/data/stock-candlesticks/batch", "api/v2/market/data/etf-candlesticks/batch"}:
            symbols = params["symbols"]
            symbols = symbols.split(",") if isinstance(symbols, str) else list(symbols)
            groups = []
            for symbol in symbols:
                rows = bar_rows(symbol)
                if params.get("adjust_kind") == "forward":
                    rows = [
                        {**row, **{field: float(row[field]) * 0.8 for field in ("open", "high", "low", "close")}}
                        for row in rows
                    ]
                groups.append({"symbol": symbol, "total": len(rows), "items": rows})
            return FakeHTTPResponse({"code": 0, "message": "success", "data": groups})
        if suffix == "api/v1/market/data/stock-adjust-factor":
            return FakeHTTPResponse({
                "code": 0,
                "message": "success",
                "data": {"pageNum": 1, "pageSize": 50, "pages": 1, "total": 3, "records": factor_rows()},
            })
        raise AssertionError(f"Unexpected synthetic request: {suffix}")

    return get


def test_installed_distribution_is_not_editable_or_loaded_from_repo():
    distribution = importlib.metadata.distribution("ftshare-qlib")
    self_direct_url = distribution.read_text("direct_url.json")
    if self_direct_url:
        info = json.loads(self_direct_url)
        assert not info.get("dir_info", {}).get("editable", False)
    package_file = Path(ftshare_qlib.__file__).resolve()
    assert not package_file.is_relative_to((REPO / "src").resolve())
    assert package_file.is_relative_to(Path(sys.prefix).resolve())
    assert not any(Path(entry).resolve() == (REPO / "src").resolve() for entry in sys.path if entry)


def test_public_sdk_is_the_installed_pypi_package_not_a_repo_fallback():
    assert importlib.metadata.version("ftshare") == "1.0.25"
    sdk_file = Path(ftshare.__file__).resolve()
    assert not sdk_file.is_relative_to((REPO / "src").resolve())
    assert not sdk_file.is_relative_to((REPO.parent / "FTShare-python-sdk").resolve())
    assert sdk_file.is_relative_to(Path(sys.prefix).resolve())
    assert not (REPO / "src" / "ftshare").exists()
    assert PublicFtshareClient is not None
    assert sdk_base_url().startswith("http")
    assert "market.ft.tech/gateway" not in sdk_base_url()


def test_installed_package_has_vendor_resources_and_no_source_tree_globals():
    from ftshare_qlib import cli

    assert not hasattr(cli, "ROOT")
    assert not hasattr(cli, "SDK")
    root = importlib.resources.files("ftshare_qlib")
    for relative in (
        "vendor/qlib-0.9.7/UPSTREAM.json",
        "vendor/qlib-0.9.7/LICENSE",
        "vendor/qlib-0.9.7/scripts/dump_bin.py",
        "vendor/qlib-0.9.7/scripts/check_data_health.py",
    ):
        assert root.joinpath(relative).is_file(), relative
    assert get_pinned_script_dir() == Path(str(root.joinpath("vendor/qlib-0.9.7/scripts")))


def test_doctor_from_outside_repo_writes_only_to_workspace(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "isolated-workspace"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("FTSHARE_SDK_SRC", None)
    env["FTSHARE_API_KEY"] = SECRET
    run = subprocess.run(
        [sys.executable, "-m", "ftshare_qlib", "doctor", "--workspace", str(workspace)],
        cwd=outside,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    doctor_path = workspace / "doctor.json"
    assert doctor_path.is_file()
    report = json.loads(doctor_path.read_text(encoding="utf-8"))
    assert report["workspace"] == str(workspace.resolve())
    assert report["ftshare_sdk_importable"] is True
    assert report["ftshare_version"] == "1.0.25"
    assert report["vendor_verified"] is True
    assert report["key_present"] is True
    assert SECRET not in doctor_path.read_text(encoding="utf-8")
    assert not (REPO / "doctor.json").exists()
    assert not (REPO / "ftshare-qlib-workspace").exists()


def test_machine_json_is_ascii_for_unicode_windows_workspace(tmp_path):
    """Never let a locale-specific subprocess decoder corrupt machine JSON."""
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "数据-workspace-雪"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("FTSHARE_SDK_SRC", None)
    env["PYTHONUTF8"] = "0"
    run = subprocess.run(
        [sys.executable, "-m", "ftshare_qlib", "doctor", "--workspace", str(workspace)],
        cwd=outside,
        env=env,
        capture_output=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    # stdout is a transport, not a locale-dependent text rendering API.
    report = json.loads(run.stdout.decode("ascii"))
    assert report["workspace"] == str(workspace.resolve())
    persisted = json.loads((workspace / "doctor.json").read_text(encoding="utf-8"))
    assert persisted["workspace"] == report["workspace"]


def test_default_workspace_is_dedicated_directory_under_current_directory(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.delenv("FTSHARE_API_KEY", raising=False)
    assert main(["doctor"]) == 0
    expected = (outside / "ftshare-qlib-workspace").resolve()
    report = json.loads((expected / "doctor.json").read_text(encoding="utf-8"))
    assert report["workspace"] == str(expected)
    assert report["key_present"] is False
    assert not (REPO / "ftshare-qlib-workspace").exists()


def test_mock_cli_fetch_and_build_from_outside_repo_use_installed_sdk_and_workspace(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "user-workspace"
    config_path = outside / "config.json"
    config_path.write_text(json.dumps({
        "universe": ["600000.SH", "000001.SZ"],
        "start_date": "2024-01-02",
        "end_date": "2024-01-06",
        "adjustment_mode": "forward_snapshot",
        "workers": 1,
        "paths": {
            "raw_dir": "data/raw",
            "staging_dir": "data/staging",
            "provider_dir": "data/provider",
            "report_dir": "data/reports",
        },
    }), encoding="utf-8")
    monkeypatch.chdir(outside)
    monkeypatch.setenv("FTSHARE_API_KEY", SECRET)
    monkeypatch.delenv("FTSHARE_BASE_URL", raising=False)
    calls: list[dict] = []
    monkeypatch.setattr(requests.Session, "get", _fake_get(calls))
    src_before = _source_tree(REPO / "src")

    assert main(["--workspace", str(workspace), "fetch", "--config", str(config_path)]) == 0
    assert main(["build", "--config", str(config_path), "--workspace", str(workspace)]) == 0

    raw = workspace / "data" / "raw"
    staging = workspace / "data" / "staging"
    reports = workspace / "data" / "reports"
    assert len(calls) == 5
    assert all(call["url"].startswith(sdk_base_url()) for call in calls)
    assert all(call["headers"].get("FTSHARE_API_KEY") == SECRET for call in calls)
    assert all("Authorization" not in call["headers"] and "Bearer" not in json.dumps(call["headers"]) for call in calls)
    assert len(list(raw.glob("calendar__*.json"))) == 1
    assert len(list(raw.glob("day_batch_000__*.json"))) == 1
    assert len(list(raw.glob("forward_batch_001__*.json"))) == 1
    assert len(list(raw.glob("factor_SH600000__*.json"))) == 1
    assert len(list(raw.glob("factor_SZ000001__*.json"))) == 1
    for path in raw.glob("*.json"):
        wrapper = json.loads(path.read_text(encoding="utf-8"))
        assert "headers" not in wrapper["request"]
        assert SECRET not in json.dumps(wrapper["request"])
    assert sorted(path.name for path in staging.glob("*.parquet")) == ["sh600000.parquet", "sz000001.parquet"]
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["adjustment_mode"] == "forward_snapshot"
    assert manifest["calendar"]["days"] == 3
    assert manifest["universe"] == ["SH600000", "SZ000001"]
    assert (staging / "canonical.duckdb").is_file()
    events = json.loads((reports / "requests.json").read_text(encoding="utf-8"))
    assert len(events) == 5
    summary = json.loads((reports / "summary.json").read_text(encoding="utf-8"))
    assert summary["calendar"]["days"] == 3
    assert scan_secret(workspace, SECRET) == []
    assert scan_secret(outside, SECRET) == []
    assert scan_secret(REPO / "src", SECRET) == []
    assert _source_tree(REPO / "src") == src_before
    for name in ("doctor.json", "ftshare-qlib-workspace", "raw", "staging", "provider", "reports", "_build_work"):
        assert not (REPO / name).exists()
