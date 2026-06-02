"""Scenario / stress analysis via per-asset-class return shocks.

A shock is a dict mapping asset_class -> return (e.g. {'equity': -0.30}). It is
applied to each holding's current value through the holding's classification.
Named historical scenarios are loaded from data/scenarios.yaml; the custom tool
supplies shocks directly. Pure: no UI, no fetcher.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml


def load_scenarios(path: str | Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("scenarios", [])


def apply_shock(ctx, shocks: Dict[str, float]) -> dict:
    """Apply per-asset-class return shocks to current holding values.

    Returns before/after totals and a per-asset-class breakdown. Holdings that
    can't be valued are skipped; asset classes absent from *shocks* get 0%.
    """
    md = ctx.market_data
    pf = ctx.portfolio

    by_ac: Dict[str, dict] = {}
    before_total = 0.0
    after_total = 0.0

    for h in pf.holdings:
        value = pf.holding_value(h, md)
        if value is None:
            continue
        ac = h.asset_class or "other"
        shock = float(shocks.get(ac, 0.0))
        after = value * (1.0 + shock)

        before_total += value
        after_total += after
        rec = by_ac.setdefault(ac, {"before": 0.0, "after": 0.0, "shock": shock})
        rec["before"] += value
        rec["after"] += after
        rec["shock"] = shock

    rows = []
    for ac, d in by_ac.items():
        change = d["after"] - d["before"]
        rows.append({
            "asset_class": ac,
            "shock": d["shock"],
            "before": d["before"],
            "after": d["after"],
            "change": change,
            "change_pct": (change / d["before"]) if d["before"] else None,
        })

    total_change = after_total - before_total
    return {
        "before_total": before_total,
        "after_total": after_total,
        "total_change": total_change,
        "total_change_pct": (total_change / before_total) if before_total else None,
        "by_asset_class": rows,
    }


def present_asset_classes(ctx) -> List[str]:
    """Asset classes actually present in the portfolio (for the custom tool)."""
    return list(ctx.portfolio.asset_class_breakdown(ctx.market_data).keys())
