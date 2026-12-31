# Versions and provenance

This document separates the public adapter's verified baseline from historical internal experiments and pending upstream acceptance.

## Public baseline

| Component | Public contract / current note |
| --- | --- |
| Repository identity | `CaptainChuan/ftshare-qlib`, personal community/unofficial candidate; not claimed public or Qlib-accepted |
| Research baseline | `8a165037314818e6d6b93dc165841e5582063a74` |
| Adapter schema | `ftshare-day-1.0` |
| Adapter package snapshot | `0.1.0` in the current candidate source |
| Python | `>=3.10,<3.13`; Python 3.12 is the primary verified environment |
| FtShare Python SDK | **`ftshare==1.0.25` is required and pinned in the public install contract** |
| Qlib optional dependency | `pyqlib==0.9.7` (plus `lightgbm==4.6.0`) |
| Storage | Local Parquet + DuckDB standard layer; user-selected workspace |
| Credentials | `FTSHARE_API_KEY` in the user's environment only |
| Network boundary | Explicit `fetch` subcommand or `run --fetch`; default/cache-only behavior is required |

The current source aligns the `ftshare-qlib` distribution/console entry point, global `--workspace`, and `ftshare==1.0.25` dependency. The `fetch` subcommand is an explicit network operation; the composite `run` command requires `--fetch` for network access. A clean non-editable wheel install of the core package passed 159 tests and 97 subtests without network access; `pip check` was clean and two pandas warnings were non-failing. The optional Qlib 0.9.7 extra is also installed and exercised below. Current-main native building and the official upstream full pipeline remain separate acceptance gates rather than implied consequences of those bounded checks.

## Bounded, independently executed checks

The public adapter has a completed synthetic Qlib 0.9.7 check: two instruments over 260 dates, 520 bars, all nine fields read back, Alpha158 as 520×158 features and 520×1 labels, and a LightGBM smoke on 220 training / 176 test rows. Package inspection found 73 source/document texts plus wheel and sdist archives with no release-gate finding. These checks use explicitly synthetic inputs, not performance or production guarantees.

Separately, a user explicitly authorized a bounded real FtShare smoke path. It used the public SDK `ftshare==1.0.25`, with a fresh query for the CN calendar, raw/forward daily observations for 510300.SH, the ETF adjustment factor, then a master lookup for the same ETF and its NAV/share records for 2026-12-28–2026-12-30. The description was found on the first master page; NAV and share were each obtained in a bounded request. NAV is preserved as `510300.OF`, with its source publication dates; the underlying `SH510300` daily-series identity is not silently substituted. A later retry of the same validation read the already retrieved NAV and master responses, explicitly labelled as cache reuse, rather than claiming a second fresh fetch.

The real path passed nested ETF standardization, dump, and a real Qlib 0.9.7 `D.features` readback of shape 3×9, across three authorized trading days. Maximum original-price reconstruction error was below `6.22e-7` yuan. No headers or actual API key was serialized to disk, and data and private validation files are not uploaded into the repository. This is not a full-universe, historical PIT, public archive or performance result.

Hosted current-main native and official-pipeline acceptance are separate checks. Local main construction was not declared successful without the Microsoft compiler required by upstream; the hosted native gate exists to test the documented environment, not to hide that limitation. Neither the static configuration subset nor the older Qlib 0.9.7 checks is represented as a completed official upstream full-matrix run.

## What the baseline is not

- The local historical **149-item** test/adapter state is an internal historical compatibility baseline, not the current public package install state and not the complete Qlib distribution.
- The vendored `qlib-0.9.7/scripts` directory contains pinned helper scripts with provenance; it is not a claim that all Qlib 0.9.7 workflows, services or notebooks have been tested.
- No public document should quote internal report numbers, real PIT observations, OLE files, model hashes or strategy returns as package evidence.

## Upgrade rules

When changing an upstream dependency or source contract:

1. record the exact version and source commit;
2. keep the old user workspace readable or fail with a clear schema error;
3. re-run offline tests and a secret scan;
4. keep real FtShare data and API responses outside the repository;
5. update this table and the relevant boundary document before describing the change as verified.
