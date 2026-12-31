"""Runbook CLI: fetch -> build -> dump -> readback -> health -> alpha158 smoke.

The installed adapter never assumes a source checkout or a sibling SDK.  All
relative output paths are resolved against an explicit user workspace (or the
dedicated ``ftshare-qlib-workspace`` directory under the current directory).
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

from . import __version__
from .client import FtShareClient, day_str, ms, sdk_base_url
from .io import atomic_json, scan_secret
from .normalize import normalize_symbol
from .pipeline import build_stage, dump_qlib, get_pinned_script_dir

DEFAULT_WORKSPACE_NAME = "ftshare-qlib-workspace"


def default_workspace() -> Path:
    """Return the dedicated workspace under the user's current directory."""
    return (Path.cwd() / DEFAULT_WORKSPACE_NAME).resolve()


def config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".toml":
        import tomllib
        obj = tomllib.loads(text)
    else:
        obj = json.loads(text)
    if obj.get("asset_type") == "etf":
        from .expansion.etf_pipeline import _symbol as canonical_etf_symbol
        symbols = [canonical_etf_symbol(s) for s in obj["universe"]]
    else:
        symbols = [normalize_symbol(s) for s in obj["universe"]]
    if len(symbols) != len(set(symbols)) or not symbols:
        raise ValueError("Universe must be nonempty and deduplicated")
    obj["start_date"] = day_str(obj["start_date"])
    obj["end_date"] = day_str(obj["end_date"])
    if ms(obj["end_date"]) < ms(obj["start_date"]) or ms(obj["end_date"]) - ms(obj["start_date"]) > 366 * 86400 * 1000:
        raise ValueError("start/end must span between 0 and ~12 calendar months; split a longer request explicitly")
    paths = obj.get("paths") or {}
    if not isinstance(paths, dict):
        raise ValueError("paths must be a mapping when explicitly provided")
    obj["paths"] = paths
    obj["universe"] = symbols
    return obj


def _resolve_path(base: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def path_map(obj: dict, name: str, workspace: Path | None = None) -> Path:
    base = (Path(workspace).expanduser() if workspace is not None else default_workspace()).resolve()
    paths = obj.get("paths") or {}
    value = paths.get(name + "_dir", paths.get(name))
    if value is None:
        raise KeyError(f"Missing configured path for {name!r}")
    return _resolve_path(base, value)


def _configured_endpoint(obj: dict) -> str | None:
    """Return an explicit user base URL, or None to use the SDK default."""
    value = obj.get("base_url", obj.get("endpoint"))
    return str(value) if value else None


def _add_workspace_option(parser: argparse.ArgumentParser, *, suppress: bool = False) -> None:
    parser.add_argument(
        "--workspace",
        type=Path,
        default=argparse.SUPPRESS if suppress else None,
        help="User-owned working directory for caches, reports and providers "
             "(default: ./ftshare-qlib-workspace).",
    )


def _doctor(workspace: Path) -> int:
    report = {
        "adapter_version": __version__,
        "python": sys.executable,
        "python_version": sys.version,
        "workspace": str(workspace),
        "sdk_source": "installed public ftshare package",
        "qib": False,
        "qlib_version": None,
        "pyarrow": False,
        "duckdb": False,
        "key_present": bool(os.environ.get("FTSHARE_API_KEY")),
        "vendor_release": "0.9.7",
    }
    for module in ["qlib", "lightgbm", "pyarrow", "duckdb"]:
        try:
            m = __import__(module)
            report[module] = getattr(m, "__version__", "available")
            if module == "qlib":
                report["qib"] = True
                report["qlib_version"] = m.__version__
        except ImportError:
            report[module] = False
    try:
        report["vendor"] = str(get_pinned_script_dir())
        report["vendor_verified"] = True
    except Exception as exc:
        report["vendor_verified"] = False
        report["vendor_error"] = str(exc)
    try:
        from ftshare.client import FtshareClient as _SdkClient  # noqa: F401
        report["ftshare_sdk_importable"] = True
        report["ftshare_version"] = importlib.metadata.version("ftshare")
        report["ftshare_default_base_url"] = sdk_base_url()
    except Exception as exc:
        report["ftshare_sdk_importable"] = False
        report["ftshare_sdk_import_error"] = type(exc).__name__
        report["sdk_source"] = "public ftshare package unavailable"
    # Machine-readable stdout must survive a Windows GBK parent reading UTF-8.
    # Files remain UTF-8 through atomic_json; escaping does not change the data.
    print(json.dumps(report, ensure_ascii=True, indent=2))
    atomic_json(workspace / "doctor.json", report)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ftshare-qlib", description="Community, unofficial FtShare daily CN data -> locally validated Qlib provider; research only")
    p.add_argument("--version", action="version", version=__version__)
    _add_workspace_option(p)
    sub = p.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor")
    _add_workspace_option(doctor, suppress=True)
    for name in ["fetch", "build", "dump", "verify", "health", "alpha158"]:
        q = sub.add_parser(name)
        q.add_argument("--config", dest="config_path", type=Path)
        _add_workspace_option(q, suppress=True)
        if name == "fetch":
            q.add_argument("--refresh", action="store_true")
    q = sub.add_parser("run", help="Complete local pipeline. fetch is an explicit flag, never implicit.")
    q.add_argument("--config", dest="config_path", type=Path, required=True)
    q.add_argument("--fetch", action="store_true", help="Fetch only explicitly configured stock symbols from FtShare")
    q.add_argument("--refresh", action="store_true", help="Force network fetch even when matching raw cache exists")
    q.add_argument("--skip-experiment", action="store_true")
    _add_workspace_option(q, suppress=True)
    etf = sub.add_parser("etf", help="Build ETF provider, daily/minute features and deterministic research candidates")
    etf.add_argument("--config", dest="config_path", type=Path, required=True)
    etf.add_argument("--fetch", action="store_true", help="Fetch only explicitly configured ETFs")
    etf.add_argument("--refresh", action="store_true", help="Force network fetch even when matching raw cache exists")
    etf.add_argument("--skip-research", action="store_true", help="Verify provider and data quality before running candidates")
    _add_workspace_option(etf, suppress=True)
    args = p.parse_args(argv)
    workspace = (args.workspace.expanduser() if args.workspace is not None else default_workspace()).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    if args.command == "doctor":
        return _doctor(workspace)
    if not getattr(args, "config_path", None):
        p.error("This subcommand needs --config <path>")
    obj = config(args.config_path)
    if args.command == "etf":
        from .expansion.etf_runtime import run_etf
        result = run_etf(obj, workspace, fetch_data=args.fetch, refresh=args.refresh, implement_research=not args.skip_research)
        print(json.dumps(result, ensure_ascii=True, default=str, allow_nan=False))
        print(f"ETF workflow: {result['status']}")
        return 0
    paths = {
        "raw_dir": workspace / "raw",
        "staging_dir": workspace / "staging",
        "provider_dir": workspace / "provider",
        "report_dir": workspace / "reports",
        **obj["paths"],
    }
    paths = {k: _resolve_path(workspace, v) for k, v in paths.items()}
    obj["paths"] = paths
    raw_dir, staging, provider, out = paths["raw_dir"], paths["staging_dir"], paths["provider_dir"], paths["report_dir"]
    endpoint = _configured_endpoint(obj)
    if args.command in ["fetch", "run"] and (args.command == "fetch" or args.fetch or args.refresh):
        client_kwargs = {"workers": int(obj.get("workers", 3))}
        if endpoint is not None:
            client_kwargs["endpoint"] = endpoint
        client = FtShareClient(raw_dir, **client_kwargs)
        result = client.gather(obj["universe"], obj["start_date"], obj["end_date"], refresh=args.refresh, forward_samples=obj["universe"], max_samples=20)
        atomic_json(out / "requests.json", result["events"])
        print(f"fetch: {len(result['events'])} raw records -> {raw_dir}")
    if args.command in ["build", "run"]:
        if obj.get("adjustment_mode") == "forward_snapshot":
            from .forward_snapshot import stage_forward_snapshot
            summary = stage_forward_snapshot(raw_dir, staging, obj["universe"], obj["start_date"], obj["end_date"])
        else:
            summary = build_stage(raw_dir, staging, obj["universe"], obj["start_date"], obj["end_date"])
        atomic_json(out / "summary.json", {k: v for k, v in summary.items() if k != "files"})
        print(f"build: {len(summary['symbols'])} symbols, {summary['calendar']['days']} exchange days -> {staging}")
    if args.command in ["dump", "run"]:
        result = dump_qlib(staging, provider, out.parent / "_build_work", workers=2)
        atomic_json(out / "dump.json", result)
        print(f"dump: {result['universe']} instruments, {result['calendar_days']} days -> {provider}")
    if args.command in ["verify", "run"]:
        from .verify import readback
        result = readback(staging, provider, out)
        atomic_json(out / "readback_summary.json", result)
        print(f"readback: {result['status']}, {result['verified_price_bars']} bars; raw reconstruction <= {result['max_reconstruction_abs_error_yuan']:.5g} yuan")
    if args.command in ["health", "run"]:
        from .verify import official_health
        result = official_health(provider, out)
        print(f"health: {result['outcome']} (diagnostic findings are kept, not hidden)")
    if args.command in ["alpha158", "run"] and (args.command != "run" or not args.skip_experiment):
        from .experiment import alpha158_smoke
        result = alpha158_smoke(provider, out)
        print(f"Alpha158: {result['features']}, columns={result['columns']} (no return ranking or backtest)")
    key = os.environ.get("FTSHARE_API_KEY", "")
    hits = scan_secret(raw_dir, key) + scan_secret(staging, key) + scan_secret(provider, key) + scan_secret(out, key)
    if hits:
        raise RuntimeError(f"Secret leaked in files; do not distribute them: {hits}")
    if args.command == "run":
        atomic_json(out / "run_summary.json", {"status": "complete", "statement": "Research data-path smoke only. Not a production integration, not investment advice, no orders, not a performance backtest.",
                                                "start_date": obj["start_date"], "end_date": obj["end_date"], "trading_calendar_source": "ft_v1_time_trading_calendar", "symbols": len(obj["universe"]), "output_provider": str(provider)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
