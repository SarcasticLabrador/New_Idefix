"""Monte Carlo page: forward fan chart with a historical reference overlay.

Short-history holdings are substituted with their proxy index (from the master
map) when estimating the simulation statistics, so a long (10y+) estimation
window is possible. The historical overlay, by contrast, is the portfolio's
genuine reconstructed value (no proxy), clearly distinct from the projection.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import performance as perf
from analytics import monte_carlo as mc
from core.builder import PortfolioContext, build_reporting_series
from utils.formatting import format_money, format_percent

_HIST_YEARS = 10


def _years_of(series: pd.Series) -> float:
    if series is None or series.empty:
        return 0.0
    return (series.index.max() - series.index.min()).days / 365.25


def _prepare_returns(ctx: PortfolioContext, fetcher, min_years: int):
    """Build a monthly return matrix, substituting proxies for short histories.

    Returns (return_matrix, used_proxies, skipped).
    """
    cols: Dict[str, pd.Series] = {}
    used_proxies: Dict[str, str] = {}
    skipped = []

    for ticker in ctx.portfolio.required_tickers():
        own_price = perf.reporting_price_series(ctx, ticker)
        if own_price is not None and _years_of(own_price) >= min_years:
            cols[ticker] = mc.monthly_returns(own_price)
            continue

        proxy = ctx.proxies.get(ticker)
        if proxy and proxy != ticker:
            try:
                proxy_price, _ = build_reporting_series(
                    proxy, reporting_currency=ctx.market_data.reporting_currency, fetcher=fetcher)
            except Exception:
                proxy_price = None
            if proxy_price is not None and len(proxy_price) > 2:
                cols[ticker] = mc.monthly_returns(proxy_price)
                used_proxies[ticker] = proxy
                continue

        # Fall back to the holding's own (short) history if nothing better.
        if own_price is not None and len(own_price) > 2:
            cols[ticker] = mc.monthly_returns(own_price)
        else:
            skipped.append(ticker)

    cols = {k: v for k, v in cols.items() if v is not None and not v.empty}
    if not cols:
        return pd.DataFrame(), used_proxies, skipped
    return pd.DataFrame(cols), used_proxies, skipped


def render_monte_carlo(ctx: PortfolioContext, fetcher, config: dict) -> None:
    st.subheader("Monte Carlo projection")

    mccfg = config.get("monte_carlo", {})
    default_h = int(mccfg.get("default_horizon_years", 10))
    default_paths = int(mccfg.get("default_paths", 10000))
    min_years = int(mccfg.get("min_history_years", 10))

    c1, c2 = st.columns(2)
    horizon = c1.slider("Horizon (years)", 1, 30, default_h)
    path_options = [1000, 5000, 10000, 20000]
    default_idx = path_options.index(default_paths) if default_paths in path_options else 2
    n_paths = c2.selectbox("Simulated paths", path_options, index=default_idx,
                           help="More paths give smoother percentiles but run slower.")

    hist = ctx.portfolio.historical_value_series(ctx.market_data)
    if hist is None or hist.empty:
        st.info("Not enough price history to anchor a simulation.")
        return
    start_value = float(hist.iloc[-1])
    start_date = hist.index.max()

    with st.spinner("Preparing return statistics..."):
        return_matrix, used_proxies, skipped = _prepare_returns(ctx, fetcher, min_years)
    if return_matrix.empty:
        st.info("Could not assemble enough return history (even via proxies) to simulate.")
        return

    weights = perf.holding_weights(ctx)
    with st.spinner(f"Simulating {n_paths:,} paths..."):
        res = mc.run_simulation(
            return_matrix, weights, start_value, start_date, horizon, n_paths,
            seed=None, used_proxies=used_proxies)
    if res is None:
        st.info("Not enough overlapping monthly history to estimate the simulation.")
        return

    # --- summary metrics -----------------------------------------------------
    ccy = ctx.market_data.reporting_currency
    p5, p50, p95 = res.percentiles[5][-1], res.percentiles[50][-1], res.percentiles[95][-1]
    m = st.columns(4)
    m[0].metric(f"Median in {horizon}y", format_money(p50, ccy))
    m[1].metric("5th percentile", format_money(p5, ccy))
    m[2].metric("95th percentile", format_money(p95, ccy))
    m[3].metric("Chance of a loss", format_percent(res.prob_below_start))
    if res.median_annualized is not None:
        st.caption(f"Median outcome implies about {format_percent(res.median_annualized)} "
                   f"annualised over {horizon} years (median path only).")

    # --- fan chart with historical overlay -----------------------------------
    fig = go.Figure()

    hist_window = perf.slice_window(hist, _HIST_YEARS)
    if not hist_window.empty:
        fig.add_trace(go.Scatter(
            x=hist_window.index, y=hist_window.values, mode="lines",
            name="Historical", line=dict(color="#34495e", width=2)))

    d = res.dates
    band = "rgba(41,128,185,{a})"
    fig.add_trace(go.Scatter(x=d, y=res.percentiles[95], mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d, y=res.percentiles[5], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=band.format(a=0.15),
                             name="5\u201395%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d, y=res.percentiles[75], mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d, y=res.percentiles[25], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=band.format(a=0.30),
                             name="25\u201375%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d, y=res.percentiles[50], mode="lines",
                             name="Median", line=dict(color="#2980b9", width=2)))

    fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10), height=460,
        yaxis_title=f"Portfolio value ({ccy})", xaxis_title=None,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, width="stretch")

    # --- disclosures ---------------------------------------------------------
    if used_proxies:
        st.caption("Proxy indices used for short-history holdings: "
                   + ", ".join(f"{k} \u2192 {v}" for k, v in used_proxies.items()) + ".")
    if skipped:
        st.caption("Excluded (no usable history): " + ", ".join(skipped) + ".")
    st.caption(
        "Returns are modelled as multivariate normal, with correlations taken from "
        "the historical covariance (Cholesky-factorised). The projection is highly "
        "sensitive to the estimated average return, which is uncertain \u2014 treat the "
        "fan as illustrative, not a forecast. The historical line is the portfolio's "
        "actual reconstructed value; proxies inform only the forward statistics."
    )
