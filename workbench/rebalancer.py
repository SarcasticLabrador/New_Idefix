"""Weight logic for the workbench (pure functions).

A single rule does the work: entered weights are scaled to total 100%. So
leaving existing weights unchanged and adding a new position reduces the others
proportionally (pro-rata), while editing weights directly gives exact control.
"""
from __future__ import annotations

from typing import Dict

from analytics.performance import holding_weights


def current_weights_pct(ctx) -> Dict[str, float]:
    """Current portfolio weights, by ticker, as percentages."""
    return {t: round(w * 100.0, 2) for t, w in holding_weights(ctx).items()}


def target_weights(entered_pct: Dict[str, float]) -> Dict[str, float]:
    """Scale entered (percent) weights to fractions summing to 1.

    Non-positive or missing weights are dropped. Returns {} if nothing positive.
    """
    positive = {t: float(w) for t, w in entered_pct.items()
                if w is not None and float(w) > 0}
    total = sum(positive.values())
    if total <= 0:
        return {}
    return {t: w / total for t, w in positive.items()}


def weight_changes(current: Dict[str, float], target: Dict[str, float]):
    """List of (ticker, current_weight, target_weight) over the union of tickers."""
    tickers = sorted(set(current) | set(target))
    return [(t, current.get(t, 0.0), target.get(t, 0.0)) for t in tickers]
