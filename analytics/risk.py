"""Risk metrics: volatility, rolling volatility, and historical VaR / CVaR.

Pure functions over a return series. No risk-free rate is used anywhere (a
deliberate project choice), so there are no Sharpe/Sortino measures here.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from analytics.performance import TRADING_DAYS


def volatility(returns: pd.Series, annualize: bool = True,
               periods_per_year: int = TRADING_DAYS) -> Optional[float]:
    r = returns.dropna()
    if len(r) < 2:
        return None
    vol = float(r.std(ddof=1))
    return vol * np.sqrt(periods_per_year) if annualize else vol


def rolling_volatility(returns: pd.Series, window: int = TRADING_DAYS,
                       periods_per_year: int = TRADING_DAYS) -> pd.Series:
    r = returns.dropna()
    return r.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)


def historical_var(returns: pd.Series, confidence: float = 0.95) -> Optional[float]:
    """Historical Value-at-Risk, returned as a POSITIVE loss fraction.

    e.g. 0.018 means a loss of 1.8% is the threshold not expected to be
    exceeded with the given confidence, over the return series' own horizon.
    """
    r = returns.dropna()
    if r.empty:
        return None
    quantile = float(r.quantile(1.0 - confidence))
    return -quantile


def conditional_var(returns: pd.Series, confidence: float = 0.95) -> Optional[float]:
    """Conditional VaR / Expected Shortfall: the average loss in the worst
    (1 - confidence) tail, as a POSITIVE loss fraction."""
    r = returns.dropna()
    if r.empty:
        return None
    quantile = r.quantile(1.0 - confidence)
    tail = r[r <= quantile]
    if tail.empty:
        return float(-quantile)
    return float(-tail.mean())
