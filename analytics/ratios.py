"""Benchmark-relative analytics.

All measured against a user-chosen benchmark return series (no risk-free rate).
Portfolio and benchmark are aligned to their common dates first.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from analytics.performance import TRADING_DAYS


def _align(port: pd.Series, bench: pd.Series) -> Tuple[pd.Series, pd.Series]:
    df = pd.concat([port.rename("p"), bench.rename("b")], axis=1, join="inner").dropna()
    return df["p"], df["b"]


def active_returns(port: pd.Series, bench: pd.Series) -> pd.Series:
    p, b = _align(port, bench)
    return p - b


def tracking_error(port: pd.Series, bench: pd.Series, annualize: bool = True,
                   periods_per_year: int = TRADING_DAYS) -> Optional[float]:
    a = active_returns(port, bench)
    if len(a) < 2:
        return None
    te = float(a.std(ddof=1))
    return te * np.sqrt(periods_per_year) if annualize else te


def active_return(port: pd.Series, bench: pd.Series, annualize: bool = True,
                  periods_per_year: int = TRADING_DAYS) -> Optional[float]:
    """Mean benchmark-relative return (the portfolio's excess over benchmark)."""
    a = active_returns(port, bench)
    if a.empty:
        return None
    mean = float(a.mean())
    return mean * periods_per_year if annualize else mean


def information_ratio(port: pd.Series, bench: pd.Series,
                      periods_per_year: int = TRADING_DAYS) -> Optional[float]:
    te = tracking_error(port, bench, True, periods_per_year)
    ar = active_return(port, bench, True, periods_per_year)
    if te is None or ar is None or te == 0:
        return None
    return ar / te


def beta(port: pd.Series, bench: pd.Series) -> Optional[float]:
    p, b = _align(port, bench)
    if len(b) < 2:
        return None
    var = float(np.var(b, ddof=1))
    if var == 0:
        return None
    cov = float(np.cov(p, b, ddof=1)[0, 1])
    return cov / var


def growth_of_100(port: pd.Series, bench: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Both series rebased to 100 over their common window, for charting."""
    p, b = _align(port, bench)
    gp = 100.0 * (1.0 + p).cumprod()
    gb = 100.0 * (1.0 + b).cumprod()
    return gp, gb
