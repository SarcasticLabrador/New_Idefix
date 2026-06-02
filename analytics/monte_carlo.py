"""Correlated Monte Carlo simulation of portfolio value.

Asset returns are modelled as multivariate normal. Each step draws correlated
returns using the Cholesky factor of the historical covariance matrix, so the
interdependencies between holdings are preserved explicitly (not just folded
into a portfolio variance). We simulate at monthly steps and keep only the
portfolio-value paths, which keeps memory modest even for many paths.

estimate_mu_cov() and simulate_paths() are separated so the workbench (Phase 6)
can estimate once and re-simulate cheaply under different weights.

Pure module: no UI, no fetcher. Proxy substitution for short-history holdings
happens in the caller, which supplies the already-substituted return matrix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12
_MIN_OBS = 12  # need at least a year of monthly observations to estimate


@dataclass
class SimulationResult:
    horizon_years: int
    steps: int
    n_paths: int
    start_value: float
    start_date: pd.Timestamp
    dates: pd.DatetimeIndex
    percentiles: Dict[int, np.ndarray] = field(default_factory=dict)
    terminal_values: np.ndarray = field(default_factory=lambda: np.array([]))
    prob_below_start: Optional[float] = None
    median_annualized: Optional[float] = None
    used_proxies: Dict[str, str] = field(default_factory=dict)
    assets: List[str] = field(default_factory=list)
    note: Optional[str] = None


def monthly_returns(price_series: pd.Series) -> pd.Series:
    """Month-end simple returns from a (daily) price series."""
    if price_series is None or price_series.empty:
        return pd.Series(dtype="float64")
    return price_series.resample("ME").last().pct_change().dropna()


def estimate_mu_cov(return_matrix: pd.DataFrame):
    """Mean vector and covariance over the common (all-assets-present) window."""
    rm = return_matrix.dropna(how="any")
    if rm.shape[0] < _MIN_OBS or rm.shape[1] < 1:
        return None
    mu = rm.mean().values.astype("float64")
    cov = rm.cov().values.astype("float64")
    return mu, cov, list(rm.columns), rm.index


def _safe_cholesky(cov: np.ndarray) -> np.ndarray:
    """Cholesky factor, repairing a non-PSD covariance by flooring eigenvalues."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 1e-12, None)
        repaired = (vecs * vals) @ vecs.T
        return np.linalg.cholesky(repaired + 1e-12 * np.eye(cov.shape[0]))


def simulate_paths(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray,
                   steps: int, n_paths: int, start_value: float,
                   seed: Optional[int] = None) -> np.ndarray:
    """Simulate portfolio value paths. Returns array shape (n_paths, steps + 1).

    Each step draws correlated asset returns r = mu + L z (z standard normal,
    L the Cholesky factor of cov), forms the portfolio return w . r, and
    compounds. Only portfolio values are retained.
    """
    rng = np.random.default_rng(seed)
    L = _safe_cholesky(cov)
    n_assets = len(weights)

    values = np.full(n_paths, float(start_value))
    out = np.empty((n_paths, steps + 1), dtype="float64")
    out[:, 0] = values
    for s in range(steps):
        z = rng.standard_normal((n_paths, n_assets))
        asset_returns = mu + z @ L.T            # (n_paths, n_assets)
        port_returns = asset_returns @ weights  # (n_paths,)
        values = values * (1.0 + port_returns)
        np.maximum(values, 0.0, out=values)     # value cannot go negative
        out[:, s + 1] = values
    return out


def run_simulation(return_matrix: pd.DataFrame, weights: Dict[str, float],
                   start_value: float, start_date: pd.Timestamp, horizon_years: int,
                   n_paths: int, *, percentiles: Sequence[int] = (5, 25, 50, 75, 95),
                   seed: Optional[int] = None, used_proxies: Optional[Dict[str, str]] = None,
                   note: Optional[str] = None) -> Optional[SimulationResult]:
    est = estimate_mu_cov(return_matrix)
    if est is None:
        return None
    mu, cov, cols, _ = est

    w = np.array([float(weights.get(c, 0.0)) for c in cols], dtype="float64")
    if w.sum() <= 0:
        w = np.full(len(cols), 1.0 / len(cols))  # equal-weight fallback
        note = (note + " " if note else "") + "Weights were unavailable; used equal weights."
    else:
        w = w / w.sum()

    steps = horizon_years * MONTHS_PER_YEAR
    paths = simulate_paths(w, mu, cov, steps, n_paths, start_value, seed=seed)

    dates = pd.date_range(start=start_date, periods=steps + 1, freq="ME")
    pct = {p: np.percentile(paths, p, axis=0) for p in percentiles}
    terminal = paths[:, -1]
    prob_below = float(np.mean(terminal < start_value))
    median_terminal = float(np.median(terminal))
    median_ann = ((median_terminal / start_value) ** (1.0 / horizon_years) - 1.0
                  if start_value > 0 and horizon_years > 0 else None)

    return SimulationResult(
        horizon_years=horizon_years, steps=steps, n_paths=n_paths,
        start_value=start_value, start_date=start_date, dates=dates,
        percentiles=pct, terminal_values=terminal, prob_below_start=prob_below,
        median_annualized=median_ann, used_proxies=used_proxies or {},
        assets=cols, note=note,
    )
