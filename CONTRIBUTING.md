# Contributing

Thank you for helping with this personal community adapter. Contributions are welcome as reviewable, reproducible changes; they are not an invitation to treat this project as an official Qlib or FTShare integration.

## Before opening a change

1. Read `README.md`, `docs/data-boundaries.md`, `docs/ftshare-access.md`, and `docs/VERSIONS.md`.
2. Keep changes inside the public adapter scope. Do not copy internal reports, evidence summaries, customer data, real API responses, PIT/OLE files, models, provider binaries, virtual environments or API keys.
3. Use only user-owned, synthetic or clearly redistributable fixtures. A static stock/ETF list must be labelled `explicit_static_demo_not_PIT`; never present it as historical index membership or a tradable universe.
4. Do not claim a first successful real-data fetch, background attribution, official acceptance or strategy performance unless the claim is independently verified and approved for public wording.

## Tests and review

The default review path is offline:

```powershell
python -m pytest -q
```

Tests must not need `FTSHARE_API_KEY` or contact the network. Real-data checks belong in a user's private workspace and must not be committed. If a change touches the fetch path, document the request identity, pagination, calendar, adjustment, cache and secret-handling behavior without pasting raw payloads.

The current core install-state evidence is a clean non-editable wheel run with 158 passing tests and 97 passing subtests; two pandas warnings were non-failing and `pip check` was clean. Do not extend that result to the optional `[qlib]` extra or the full Qlib pipeline without a separate run.

When the CLI or packaging changes, re-check all of the following together:

- `src/ftshare_qlib/cli.py` help and entry point;
- `pyproject.toml` project name, console script and the explicit `ftshare==1.0.25` requirement;
- the global `--workspace` contract and relative path resolution;
- the explicit `fetch` subcommand / `run --fetch` network boundary;
- an offline test run in a clean virtual environment.

## Documentation and licensing

Use English for the public README and concise user-facing instructions; add Chinese clarification to `docs/` when it helps avoid a data-rights or reproducibility misunderstanding. Keep the adapter's own source under the MIT license and preserve third-party notices and provenance for Qlib helper files. Qlib and the FTShare SDK being MIT licensed does not grant rights to redistribute FTShare data.

The personal invitation URL may appear only in `README.md` and `docs/ftshare-access.md`, with the maintainer-personal/non-official disclaimer immediately next to it. Do not repeat that URL in source, examples, package metadata, upstream RFC/PR text or other documentation.
