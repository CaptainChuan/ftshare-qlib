# Data and evidence boundaries

本适配器的公开价值是“把用户明确授权取得的数据整理成可检查的本地研究输入”，不是提供数据仓、荐股服务或收益证明。

## Included in the public package

| Item | Treatment |
| --- | --- |
| Adapter source and tests | MIT-licensed project code; offline tests should not need a Key |
| Configuration examples | Clean, small and clearly labelled `explicit_static_demo_not_PIT` universes |
| Request/normalization contracts | Field, date, calendar, factor, pagination and readback checks |
| Local output layout | User-selected workspace guidance; generated data stays outside the repository |
| Qlib helper provenance | Pinned helper-script provenance and license notice, not a full Qlib distribution claim |

## Explicitly excluded

- FtShare raw responses, daily or minute bars, factor snapshots, ETF baskets, NAV/share files, PIT/OLE downloads and any real observation cache.
- Internal reports, evidence summaries, customer data, credentials, virtual environments, provider binaries and model files.
- A historical index membership claim, a complete non-ST/tradable universe, a survivorship-free PIT guarantee or a real-execution guarantee.
- Backtest returns, rankings, recommendations, account results, order records or any promise of future performance.

## Static demo versus PIT

Every example universe is a hand-written static list for a small smoke path. It is **not** a historical index constituent list and must not be used to infer a point-in-time universe. A future PIT extension must carry an explicit `source_as_of`, coverage interval, quality label and completeness check; it must not backfill history from the current membership list.

## Adjustment and missing-data wording

The adapter may compute a local factor from the source adjustment contract and preserve raw quantities for readback. It must not silently substitute an unrelated factor, fill missing exchange-calendar bars with zero, or turn a health warning into a performance conclusion. If a source field, page or date is unavailable, fail clearly or retain an explicit missing marker.

## Public evidence rule

Code-level behavior can be documented from source and offline tests. Real-data behavior requires a user-owned run and a reproducible private evidence record. Until that evidence is independently checked, use “target contract”, “designed to”, or “pending verification”, not “first fetch succeeded”, “production-ready”, “officially supported”, or “profitable”.
