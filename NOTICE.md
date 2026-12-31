# Third-party notices and scope

The root MIT license covers the community adapter's own source code. It does
not replace third-party copyright or grant rights to external market data.

## Qlib

This project uses Microsoft Qlib and retains a pinned subset of its official
`dump_bin.py` and `check_data_health.py` scripts. The source version, upstream
URLs and file hashes are recorded in
`src/ftshare_qlib/vendor/qlib-0.9.7/UPSTREAM.json`.

Qlib's MIT license and Microsoft copyright are retained at
`src/ftshare_qlib/vendor/qlib-0.9.7/LICENSE`.

- Project: <https://github.com/microsoft/qlib>
- Qlib is not the maintainer of this community adapter and does not endorse it.

## FtShare

The separately installed `ftshare` Python SDK is an external dependency. Its
source code is **not** copied into this repository.

- Project: <https://github.com/ftshare-lab/FTShare-python-sdk>
- SDK license: <https://github.com/ftshare-lab/FTShare-python-sdk/blob/main/LICENSE>

The SDK's MIT software license is not a license to redistribute FtShare market
data, API responses, caches, trained models or service credentials. This
repository intentionally contains none of those assets. Users access FtShare
under their own accounts, keys and applicable FtShare service terms. This
community project is not an official FtShare product.
