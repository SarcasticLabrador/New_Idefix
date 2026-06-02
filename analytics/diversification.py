"""Diversification analytics: correlation matrix and the diversification ratio.

The diversification ratio is (sum of weighted asset volatilities) / (portfolio
volatility). A value of 1 means no diversification benefit (e.g. a single asset
or perfectly correlated assets); higher values mean more benefit.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def _common(return_matrix: pd.DataFrame) -> pd.DataFrame:
    """Restrict to rows present for all assets so covariance is consistent."""
    if return_matrix is None or return_matrix.empty:
        return pd.DataFrame()
    return return_matrix.dropna(how="any")


def correlation_matrix(return_matrix: pd.DataFrame) -> pd.DataFrame:
    rm = _common(return_matrix)
    if rm.shape[1] < 1:
        return pd.DataFrame()
    return rm.corr()


def effective_n(weights: Dict[str, float]) -> Optional[float]:
    """Effective number of independent bets (inverse Herfindahl).

    1 / sum(w_i^2), where weights are fractions summing to 1.
    Returns a number between 1 (fully concentrated) and N (equal-weighted).
    """
    w = [float(v) for v in weights.values() if v and float(v) > 0]
    if not w:
        return None
    total = sum(w)
    if total <= 0:
        return None
    w = [x / total for x in w]
    s = sum(x * x for x in w)
    return 1.0 / s if s > 0 else None


def average_correlation(return_matrix: pd.DataFrame) -> Optional[float]:
    corr = correlation_matrix(return_matrix)
    if corr.shape[0] < 2:
        return None
    vals = corr.values
    iu = np.triu_indices_from(vals, k=1)
    mean = np.nanmean(vals[iu])
    return float(mean) if np.isfinite(mean) else None


def diversification_ratio(return_matrix: pd.DataFrame,
                          weights: Dict[str, float]) -> Optional[float]:
    rm = _common(return_matrix)
    if rm.shape[1] < 1:
        return None
    cols = list(rm.columns)
    w = np.array([float(weights.get(c, 0.0)) for c in cols], dtype="float64")
    if w.sum() <= 0:
        return None
    w = w / w.sum()  # renormalise over assets that have data

    cov = rm.cov().values
    vols = np.sqrt(np.diag(cov))
    weighted_avg_vol = float(np.dot(w, vols))
    port_vol = float(np.sqrt(w @ cov @ w))
    if port_vol <= 0:
        return None
    return weighted_avg_vol / port_vol
