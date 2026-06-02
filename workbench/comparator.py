"""Summarise a portfolio context into headline metrics for before/after
comparison. Pure: builds on the analytics layer, no UI or fetcher."""
from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from analytics import performance as perf
from analytics import risk
from analytics import diversification as dv
from utils.formatting import pretty_asset_class

# (key, label, kind) - kind drives formatting in the panel.
METRIC_SPECS = [
    ("total_value", "Total value", "money"),
    ("positions", "Positions", "int"),
    ("ann_return", "Annualised return (hist.)", "percent"),
    ("volatility", "Annualised volatility", "percent"),
    ("max_drawdown", "Maximum drawdown", "percent"),
    ("var", "Daily VaR (95%)", "percent"),
    ("div_ratio", "Diversification ratio", "number"),
]


def summarize_portfolio(ctx, config: dict) -> Dict[str, object]:
    md = ctx.market_data
    acfg = config.get("analytics", {})
    conf = acfg.get("var_confidence", 0.95)
    ppy = acfg.get("trading_days_per_year", 252)

    values = ctx.portfolio.historical_value_series(md)
    returns = perf.to_returns(values)
    rm = perf.reporting_return_matrix(ctx)
    weights = perf.holding_weights(ctx)

    total = ctx.portfolio.total_value(md)
    ac_raw = ctx.portfolio.asset_class_breakdown(md)
    ac_total = sum(ac_raw.values()) or 1.0
    asset_class = {pretty_asset_class(k): v / ac_total for k, v in ac_raw.items()}

    return {
        "total_value": total,
        "positions": len(ctx.portfolio.holdings),
        "ann_return": perf.annualized_return(returns, ppy),
        "volatility": risk.volatility(returns, True, ppy),
        "max_drawdown": perf.max_drawdown(values).get("max_drawdown"),
        "var": risk.historical_var(returns, conf),
        "div_ratio": dv.diversification_ratio(rm, weights),
        "asset_class": asset_class,
        "history": values,
        "weights": weights,
    }
