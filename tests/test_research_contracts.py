"""Feature-family boundary tests for the fields genuinely emitted by the engine."""
from pathlib import Path

from ftshare_qlib.expansion.research_flow import _feature_name_allowed


def test_real_etf_day_minute_features_are_allowed():
    allowed = ["intraday", "volatility20", "ret_5", "ret_20", "intraday_return", "minute_intraday_return", "downside20", "drawdown60", "amount_log", "price_nav_premium"]
    for name in allowed:
        assert _feature_name_allowed(name), name


def test_l2_and_stale_adjustment_fields_are_rejected():
    for name in ["l2", "bid_price", "bid_volume", "nav_adjustment_factor", "ex_adj_factor", "order_book", "future_feature"]:
        assert not _feature_name_allowed(name), name
