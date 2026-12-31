# FTShare → Qlib community connector

This is a **personal, community-maintained and unofficial** project by CaptainChuan. It is not an official Qlib data source or integration, not an official FTShare product, and does not imply endorsement by Qlib or FTShare. The project is maintained at [`CaptainChuan/ftshare-qlib`](https://github.com/CaptainChuan/ftshare-qlib), independently of Qlib's core repository.

The adapter turns explicitly requested FTShare daily observations into a locally validated Qlib provider for research. It does not place orders, manage accounts, host credentials, proxy user keys, or promise strategy performance.

## Data flow

```text
offline fixtures / developer mocks
          │  (default: no network)
          ▼
user config + user workspace
          │  explicit fetch / run --fetch only
          ▼
FTShare API via ftshare==1.0.25
          ▼
request-keyed raw cache (local, user-owned)
          ▼
validated Parquet + DuckDB standard layer
          ▼
Qlib dump/readback/health checks
          ▼
local Qlib provider for research
```

The data path is intentionally local. A user chooses the workspace, creates and owns the API key, and decides whether real data may be fetched. Missing bars, source revisions, exchange-calendar gaps, adjustment factors and static demo universes remain visible; the adapter does not silently turn them into investment conclusions.

## Scope and non-goals

- Current public scope: daily A-share stock data and an independently scoped ETF expansion path.
- A configured stock or ETF list is an **explicit static demo universe**, not historical index membership, not PIT, and not a claim of a tradable universe.
- No bundled market data, raw API response, PIT/OLE observation, model artifact, backtest result, account data or performance claim.
- No live trading, order routing, broker integration, portfolio recommendation or investment advice.
- Qlib and the FTShare Python SDK are MIT-licensed projects, but data access and redistribution rights are separate. Check the applicable FTShare terms and the rights for any downloaded data before sharing it.
- The FTShare SDK is an installed dependency (`ftshare==1.0.25`), not copied or vendored into this community repository.
- The pinned Qlib 0.9.7 scripts under `src/ftshare_qlib/vendor/` are provenance-preserving helper copies; they do not mean that the current `main` branch has been tested against the complete Qlib distribution.

## Verified evidence and boundaries

- A non-editable wheel install using the public `ftshare==1.0.25` SDK passed **159 tests and 97 subtests** without network access. `pip check` was clean; the two remaining pandas warnings concern synthetic constant inputs.
- A synthetic Qlib 0.9.7 provider produced 520 bars across two instruments and passed all nine-field readbacks. Alpha158 produced `520 × 158` features and `520 × 1` labels; a LightGBM smoke used 220 training and 176 test rows. Those model checks do not establish investment performance.
- With explicit user authorization and a private validation workspace, a bounded 510300.SH / 2026-12-28–2026-12-30 path verified calendar, paired raw and forward daily bars, ETF description, NAV, share, standardization, Qlib dump, and actual Qlib readback. The observed `D.features` shape was **3 × 9**, with maximum original-price reconstruction error below `6.22e-7` yuan. NAV retains its actual `.OF` identity. This is a small real-data contract demonstration, not a complete-market, PIT, production or performance result.
- Current-main native and official-pipeline acceptance are separate hosted-CI gates. They are not implied by the bounded Qlib 0.9.7 tests or this real-data demonstration. Public SDK and Qlib MIT licenses do not grant rights to redistribute service data, caches or credentials.

## Install in an isolated environment

Use a user-owned checkout and a user-owned data directory. Do not mix this workspace with an internal cache or an existing Qlib data warehouse.

```powershell
git clone https://github.com/CaptainChuan/ftshare-qlib
cd ftshare-qlib
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install ".[dev,qlib]"
```

The command is a normal package installation, not an editable checkout or an instruction to reuse an internal data warehouse. Repository publication does not imply Qlib or FTShare endorsement. For development-specific tests, use a separate virtual environment and a dataset you are authorized to access; never assume a full historical universe, continuous PIT, or unrestricted data quotas.

The command installs declared development and Qlib dependencies normally, rather than as an editable source-tree import. The optional Qlib path deliberately pins `pyqlib==0.9.7`; it is not a claim that current Qlib `main` has passed all checks. Support is declared for Python 3.10–3.12, with Python 3.12 as the primary verified environment. For development, use `pip install -e ".[dev,qlib]"` in your own isolated environment.

On Linux/macOS, the corresponding commands are:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install ".[dev,qlib]"
```


## First run: offline/developer mock path

Start with the offline test suite; it does not need an API key and does not make a network request:

```powershell
.\.venv\Scripts\python -m pytest -q
```

Use `examples/stock-demo.json` or `examples/etf-demo.json` only as a clean, explicit static demo configuration. The example symbols are placeholders for an educational smoke path; they are not PIT constituents and do not contain internal observations or performance evidence.

## Real FTShare path (explicit opt-in)

The public workspace contract is:

```powershell
ftshare-qlib --workspace <your-data-directory> fetch --config <your-config.json>
```

The `fetch` subcommand is itself the explicit network operation. For the composite pipeline, network access is opt-in with `run --fetch`; a plain `run` remains cache-only. A user-owned key is read from the environment only:

```powershell
$env:FTSHARE_API_KEY = Read-Host 'FTShare API key (kept in this shell only)'
$workspace = Join-Path $env:TEMP 'ftshare-qlib-workspace'
ftshare-qlib --workspace $workspace fetch --config examples\stock-demo.json
# Or run the complete pipeline with explicit network opt-in:
ftshare-qlib --workspace $workspace run --config examples\stock-demo.json --fetch
```

Never put a key in JSON, shell history, source, reports, issue text, screenshots or a committed file. The program is not a credential vault and must not record, store or proxy the key. After a real run, inspect the local workspace for accidental secrets before sharing any artifact.

The installed `ftshare-qlib` command exposes a global `--workspace`. Output and reports belong to that workspace or explicitly permitted user-selected paths, not to the installed package directory. Network calls require the `fetch` subcommand or an explicit `--fetch`; a plain `run` remains cache-only. See the bounded validation results above; hosted current-main and full-pipeline acceptance are tracked separately.

## Personal FTShare access

If you need real FTShare data, register through FTShare's official channels or use the following optional link: **[CaptainChuan's personal invitation link](https://ftai.chat/invite?referral=GPGMXXJHZJ)**. This is the maintainer's personal invitation link, **not** an FTShare or Qlib official recommendation, partnership or endorsement; benefits and campaign terms follow FTShare's official rules in effect at the time.

## Read the local result back into Qlib

After a successful user-owned fetch/build/dump/verify sequence, use the `build`, `dump`, `verify`, and `health` subcommands with the same `--workspace` and config, then point Qlib at the provider directory inside that workspace and run a small local readback. Keep the readback output local; it is not a release artifact. The optional Qlib extra has its own installed-package and synthetic-provider checks. Current-main native construction and the upstream full pipeline have separate acceptance boundaries; keep detailed responses, models and output data in your user-owned workspace, not in this repository.

Further boundaries, access handling and version provenance:

- [`docs/data-boundaries.md`](docs/data-boundaries.md)
- [`docs/ftshare-access.md`](docs/ftshare-access.md)
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/VERSIONS.md`](docs/VERSIONS.md)
- [`CONTRIBUTING.md`](CONTRIBUTING.md)
