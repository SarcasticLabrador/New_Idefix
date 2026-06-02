"""CSV export of holdings and summary metrics. Pure."""
from __future__ import annotations

import io

import pandas as pd

from workbench.comparator import summarize_portfolio, METRIC_SPECS
from utils.formatting import pretty_asset_class


def holdings_dataframe(ctx) -> pd.DataFrame:
    pf, md = ctx.portfolio, ctx.market_data
    ccy = md.reporting_currency
    values = pf.current_values(md)
    weights = pf.weights(md)
    rows = []
    for i, h in enumerate(pf.holdings):
        rows.append({
            "identifier": h.identifier,
            "ticker": h.ticker,
            "name": h.name or h.ticker,
            "wrapper_type": h.wrapper_type or "",
            "asset_class": pretty_asset_class(h.asset_class),
            "native_currency": h.native_currency or ccy,
            f"value_{ccy}": None if values[i] is None else round(values[i], 2),
            "weight_pct": None if weights[i] is None else round(weights[i] * 100, 2),
        })
    return pd.DataFrame(rows)


def holdings_csv(ctx) -> str:
    return holdings_dataframe(ctx).to_csv(index=False)


def metrics_csv(ctx, config: dict) -> str:
    s = summarize_portfolio(ctx, config)
    buf = io.StringIO()
    buf.write("metric,value\n")
    for key, label, _ in METRIC_SPECS:
        val = s.get(key)
        buf.write(f"{label},{'' if val is None else val}\n")
    for label, weight in s["asset_class"].items():
        buf.write(f"Allocation: {label},{round(weight * 100, 2)}%\n")
    return buf.getvalue()
