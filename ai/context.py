"""Assemble the structured context the AI report narrates.

Crucially, every number here is computed by our analytics layer; the model is
only ever asked to interpret these figures, never to calculate. Pure module.
"""
from __future__ import annotations

from typing import Dict, List

from workbench.comparator import summarize_portfolio
from utils.formatting import pretty_asset_class

# The standard asset-class set used to spot gaps.
STANDARD_CLASSES = ["equity", "fixed_income", "real_estate", "commodity", "alternative", "cash"]


def _normalize(d: Dict[str, float]) -> Dict[str, float]:
    total = sum(d.values()) or 1.0
    return {k: v / total for k, v in d.items()}


def build_report_context(ctx, config: dict) -> dict:
    md = ctx.market_data
    pf = ctx.portfolio
    s = summarize_portfolio(ctx, config)

    weights = s["weights"]  # ticker -> weight
    raw_ac = _normalize(pf.asset_class_breakdown(md))
    ccy_split = _normalize(pf.currency_breakdown(md))

    top_holdings = sorted(
        ({"ticker": h.ticker, "name": h.name or h.ticker,
          "weight": weights.get(h.ticker, 0.0),
          "asset_class": pretty_asset_class(h.asset_class)}
         for h in pf.holdings),
        key=lambda x: -x["weight"],
    )[:8]

    gaps = [pretty_asset_class(c) for c in STANDARD_CLASSES if raw_ac.get(c, 0.0) < 0.01]
    largest_class = max(raw_ac, key=raw_ac.get) if raw_ac else None
    largest_position = top_holdings[0] if top_holdings else None

    return {
        "reporting_currency": md.reporting_currency,
        "total_value": s["total_value"],
        "positions": s["positions"],
        "ann_return": s["ann_return"],
        "volatility": s["volatility"],
        "max_drawdown": s["max_drawdown"],
        "var": s["var"],
        "div_ratio": s["div_ratio"],
        "asset_class": {pretty_asset_class(k): v for k, v in raw_ac.items()},
        "currency_split": ccy_split,
        "top_holdings": top_holdings,
        "largest_asset_class": pretty_asset_class(largest_class) if largest_class else None,
        "largest_position": largest_position,
        "gaps": gaps,
    }
