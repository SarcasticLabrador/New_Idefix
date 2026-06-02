"""Efficient frontier via mean-variance optimisation (PyPortfolioOpt).

Expected returns are CAPM-implied:  E[R_i] = Rf + beta_i * (E[R_m] - Rf),
with betas estimated from historical reporting-currency returns against the
chosen benchmark, and E[R_m] from the benchmark's historical mean. These are
backward-looking and sensitive to estimation error - surfaced clearly in the UI.

Covariance uses Ledoit-Wolf shrinkage, which is more stable than the raw sample
covariance as the number of assets grows.

Pure of UI; pypfopt is imported lazily so the rest of the app runs without it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analytics.performance import reporting_price_series, holding_weights, TRADING_DAYS

_MIN_OBS = 60  # require at least ~3 months of overlapping data


@dataclass
class FrontierResult:
    expected_returns: pd.Series                      # CAPM mu, by ticker
    asset_vols: pd.Series                            # sqrt(diag(cov)), by ticker
    frontier_vol: List[float] = field(default_factory=list)
    frontier_ret: List[float] = field(default_factory=list)
    min_vol_point: Optional[Tuple[float, float]] = None      # (vol, ret)
    min_vol_weights: Dict[str, float] = field(default_factory=dict)
    max_sharpe_point: Optional[Tuple[float, float]] = None
    max_sharpe_weights: Dict[str, float] = field(default_factory=dict)
    current_point: Optional[Tuple[float, float]] = None
    risk_free: float = 0.0
    excluded: List[str] = field(default_factory=list)
    note: Optional[str] = None


def _build_price_frame(ctx) -> pd.DataFrame:
    series = {}
    for t in ctx.portfolio.required_tickers():
        s = reporting_price_series(ctx, t)
        if s is not None and len(s) > 2:
            series[t] = s
    if len(series) < 2:
        return pd.DataFrame()
    return pd.DataFrame(series).dropna()


def compute_frontier(ctx, benchmark_series: Optional[pd.Series], risk_free: float,
                     *, frequency: int = TRADING_DAYS, n_points: int = 40) -> Optional[FrontierResult]:
    """Compute the efficient frontier and key reference portfolios.

    Returns None if fewer than two holdings have overlapping price history.
    """
    try:
        from pypfopt import EfficientFrontier, expected_returns, risk_models
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyPortfolioOpt is required for the efficient frontier "
                           "(pip install -r requirements.txt).") from exc

    price_frame = _build_price_frame(ctx)
    if price_frame.empty:
        return None

    note = None
    market_prices = None
    if benchmark_series is not None and len(benchmark_series) > 1:
        combined = price_frame.join(
            benchmark_series.rename("__MKT__"), how="inner").dropna()
        if combined.shape[0] >= _MIN_OBS:
            price_frame = combined[list(price_frame.columns)]
            market_prices = combined[["__MKT__"]]
        else:
            note = ("Benchmark history overlaps too little with the holdings; "
                    "using the equal-weighted holdings as the CAPM market proxy.")
    else:
        note = ("No benchmark supplied; using the equal-weighted holdings as the "
                "CAPM market proxy.")

    if price_frame.shape[0] < _MIN_OBS:
        return FrontierResult(expected_returns=pd.Series(dtype="float64"),
                              asset_vols=pd.Series(dtype="float64"),
                              risk_free=risk_free,
                              note="Not enough overlapping price history to build a frontier.")

    mu = expected_returns.capm_return(
        price_frame, market_prices=market_prices,
        risk_free_rate=risk_free, frequency=frequency)
    cov = risk_models.CovarianceShrinkage(price_frame, frequency=frequency).ledoit_wolf()
    cov = cov.reindex(index=mu.index, columns=mu.index)
    asset_vols = pd.Series(np.sqrt(np.diag(cov.values)), index=mu.index)

    result = FrontierResult(expected_returns=mu, asset_vols=asset_vols,
                            risk_free=risk_free, note=note)

    # Minimum-variance portfolio.
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
        ef.min_volatility()
        mv_ret, mv_vol, _ = ef.portfolio_performance(verbose=False, risk_free_rate=risk_free)
        result.min_vol_point = (mv_vol, mv_ret)
        result.min_vol_weights = {k: v for k, v in ef.clean_weights().items() if v > 1e-4}
    except Exception:
        mv_ret = float(mu.min())

    # Frontier curve: the efficient (upper) portion, from min-vol return to max mu.
    ret_lo = result.min_vol_point[1] if result.min_vol_point else float(mu.min())
    ret_hi = float(mu.max())
    if ret_hi > ret_lo:
        for target in np.linspace(ret_lo, ret_hi, n_points):
            try:
                ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
                ef.efficient_return(target_return=float(target))
                r, v, _ = ef.portfolio_performance(verbose=False, risk_free_rate=risk_free)
                result.frontier_ret.append(r)
                result.frontier_vol.append(v)
            except Exception:
                continue

    # Max-Sharpe (tangency) portfolio - may fail if nothing beats the risk-free.
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
        ef.max_sharpe(risk_free_rate=risk_free)
        ms_ret, ms_vol, _ = ef.portfolio_performance(verbose=False, risk_free_rate=risk_free)
        result.max_sharpe_point = (ms_vol, ms_ret)
        result.max_sharpe_weights = {k: v for k, v in ef.clean_weights().items() if v > 1e-4}
    except Exception:
        pass

    # Current portfolio placed with the SAME mu and covariance.
    weights = holding_weights(ctx)
    order = list(mu.index)
    result.excluded = [t for t in ctx.portfolio.required_tickers() if t not in order]
    w = np.array([weights.get(t, 0.0) for t in order], dtype="float64")
    if w.sum() > 0:
        w = w / w.sum()
        cur_ret = float(w @ mu.values)
        cur_vol = float(np.sqrt(w @ cov.values @ w))
        result.current_point = (cur_vol, cur_ret)

    return result
