# Architecture and workspace contract

## Layers

1. **Configuration** — a user-authored JSON/TOML file declares a bounded date window, an explicit static demo universe and local output paths.
2. **Transport** — the adapter calls FtShare through the Python SDK, retaining request identity and response provenance in a user-owned raw cache. It does not expose or serialize the API key.
3. **Standard layer** — source bars, adjustment observations and the exchange calendar are checked for identity, pagination, duplicate dates, numeric validity and date coverage; validated records become one-symbol Parquet files plus a local DuckDB table.
4. **Qlib export** — the pinned helper scripts write to a temporary provider directory; publication occurs only after structural checks and a readback/health gate.
5. **Research** — Qlib consumes the local provider. Research artifacts remain in the user workspace and are not part of the public package.

## User-owned workspace

The intended contract is:

```text
<workspace>/
  raw/       request-keyed source cache (never commit)
  staging/   validated Parquet + DuckDB (never commit)
  provider/  Qlib binary provider (never commit)
  reports/   local diagnostics (never commit)
  build_work/ temporary atomic-build files (never commit)
```

Paths are user-selected; they must not point at an internal data warehouse. Relative paths are resolved inside the selected workspace by the stabilized CLI contract.

## CLI stabilization note

The public target command is:

```text
ftshare-qlib --workspace <workspace> fetch --config <config>
```

The current source exposes the `ftshare-qlib` entry point and global `--workspace`; `run --fetch` is the explicit network opt-in for the composite pipeline. Core wheel-install mock tests and the bounded Qlib 0.9.7 / real-data checks described in `docs/VERSIONS.md` do not replace current-main or official full-pipeline acceptance. Before publishing a new test-pass statement, re-read `src/ftshare_qlib/cli.py`, `pyproject.toml` and the installed `--help` output together.

## Safety properties

- Network access is explicit (`fetch` subcommand, or `run --fetch`); offline tests and cache-only operations remain possible.
- A static demo universe is never silently upgraded to PIT or full-market membership.
- Raw values, adjustment factors and source timestamps remain available for local readback; missingness is not silently zero-filled.
- Provider publication is atomic: a failed validation must not replace a previously valid local provider.
- No orders, broker credentials, account state, key proxying or hosted telemetry are implemented.
