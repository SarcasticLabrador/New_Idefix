"""Return and drawdown analytics, plus the shared helpers that turn a portfolio
context into reporting-currency return series.

All functions are pure (pandas/numpy in, numbers/frames out). No UI, no fetcher.
These helpers are reused by the risk, ratio, diversification, frontier and
Monte Carlo layers, so they live here in one place.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------- returns
def to_returns(prices: pd.Series) -> pd.Series:
    """Daily simple returns from a price (or value) series."""
    if prices is None or len(prices) < 2:
        return pd.Series(dtype="float64")
    return prices.astype("float64").pct_change().dropna()


def cumulative_return(returns: pd.Series) -> Optional[float]:
    if returns is None or returns.empty:
        return None
    return float((1.0 + returns).prod() - 1.0)


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> Optional[float]:
    if returns is None or returns.empty:
        return None
    growth = float((1.0 + returns).prod())
    if growth <= 0:
        return None
    return growth ** (periods_per_year / len(returns)) - 1.0


# ------------------------------------------------------------------ windowing
def slice_window(obj, years: Optional[int]):
    """Restrict a Series/DataFrame to the last *years*; None means full history."""
    if obj is None or years is None or len(obj) == 0:
        return obj
    cutoff = obj.index.max() - pd.DateOffset(years=years)
    return obj.loc[obj.index >= cutoff]


# ------------------------------------------------------------------ drawdown
def drawdown_series(value_series: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak at each point (<= 0)."""
    if value_series is None or value_series.empty:
        return pd.Series(dtype="float64")
    running_max = value_series.cummax()
    return value_series / running_max - 1.0


def max_drawdown(value_series: pd.Series) -> dict:
    """Worst peak-to-trough decline, with peak/trough/recovery dates and the
    drawdown duration in calendar days (peak to recovery, or to the latest date
    if not yet recovered)."""
    empty = {"max_drawdown": None, "peak_date": None, "trough_date": None,
             "recovery_date": None, "duration_days": None, "recovered": False}
    if value_series is None or value_series.empty:
        return empty

    dd = drawdown_series(value_series)
    trough_date = dd.idxmin()
    max_dd = float(dd.min())
    peak_date = value_series.loc[:trough_date].idxmax()
    peak_value = float(value_series.loc[peak_date])

    after = value_series.loc[trough_date:]
    recovered_points = after[after >= peak_value]
    recovery_date = recovered_points.index[0] if not recovered_points.empty else None

    end = recovery_date if recovery_date is not None else value_series.index[-1]
    duration_days = int((end - peak_date).days)

    return {
        "max_drawdown": max_dd,
        "peak_date": peak_date,
        "trough_date": trough_date,
        "recovery_date": recovery_date,
        "duration_days": duration_days,
        "recovered": recovery_date is not None,
    }


# -------------------------------------------- context -> reporting-ccy returns
def reporting_price_series(ctx, ticker: str) -> Optional[pd.Series]:
    """A holding's price history converted into the reporting currency."""
    md = ctx.market_data
    hist = md.price_history.get(ticker)
    if hist is None or hist.empty:
        return None
    # native currency of this ticker, from any holding that uses it
    native = next((h.native_currency for h in ctx.portfolio.holdings
                   if h.ticker == ticker), md.reporting_currency)
    price = hist["close"].astype("float64")
    fx = md.fx_series(native, price.index)
    rep = (price * fx).dropna()
    return rep if not rep.empty else None


def reporting_return_matrix(ctx) -> pd.DataFrame:
    """DataFrame of daily reporting-currency returns, one column per ticker."""
    cols: Dict[str, pd.Series] = {}
    for ticker in ctx.portfolio.required_tickers():
        rep = reporting_price_series(ctx, ticker)
        if rep is not None and len(rep) > 1:
            cols[ticker] = rep.pct_change()
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).dropna(how="all")


def holding_weights(ctx) -> Dict[str, float]:
    """Current portfolio weights aggregated by ticker (ignores unvalued legs)."""
    pf, md = ctx.portfolio, ctx.market_data
    weights = pf.weights(md)
    out: Dict[str, float] = {}
    for i, h in enumerate(pf.holdings):
        w = weights.get(i)
        if w is None:
            continue
        out[h.ticker] = out.get(h.ticker, 0.0) + w
    return out
