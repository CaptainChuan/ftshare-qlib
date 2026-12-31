"""FtShare to Qlib daily research adapter. Never places orders or receives account credentials."""

__version__ = "0.1.0"
SCHEMA_VERSION = "ftshare-day-1.0"
PRICE_FIELDS = ("open", "high", "low", "close")
FEATURE_FIELDS = (*PRICE_FIELDS, "volume", "factor", "money", "vwap", "change")
RAW_FIELDS = tuple(f"raw_{f}" for f in PRICE_FIELDS)

QSYMBOL_PATTERN = r"^(SH|SZ)\d{6}$"
