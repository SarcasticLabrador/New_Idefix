"""Efficient frontier visualisation with the CAPM/backward-looking disclosure."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.frontier import compute_frontier
from core.builder import PortfolioContext
from utils.formatting import format_percent, format_number


def render_frontier_chart(ctx: PortfolioContext, benchmark_series, benchmark_label: str,
                          risk_free: float, risk_free_source: str, config: dict) -> None:
    st.subheader("Efficient frontier")

    ppy = config.get("analytics", {}).get("trading_days_per_year", 252)
    try:
        with st.spinner("Optimising..."):
            res = compute_frontier(ctx, benchmark_series, risk_free, frequency=ppy)
    except Exception as exc:
        st.error(f"Could not compute the frontier: {exc}")
        return

    if res is None:
        st.info("At least two holdings with overlapping price history are needed "
                "to build an efficient frontier.")
        return
    if not res.frontier_vol and res.expected_returns.empty:
        st.info(res.note or "Not enough data to build a frontier.")
        return

    # --- disclosure ----------------------------------------------------------
    st.markdown(
        "Expected returns are **CAPM-implied** "
        "(E\\[R\\] = R_f + \u03b2\u00b7(E\\[R_m\\] \u2212 R_f)), estimated from historical "
        f"betas to the benchmark (**{benchmark_label}**) and its historical mean "
        "return. They are **backward-looking** and sensitive to estimation error, "
        "more so as the number of holdings grows. Covariance uses Ledoit-Wolf "
        f"shrinkage. Risk-free rate R_f = {format_percent(risk_free)} (from {risk_free_source})."
    )
    if res.note:
        st.caption(res.note)
    if res.excluded:
        st.caption("Excluded for lack of price history: " + ", ".join(res.excluded) + ".")

    # --- reference metrics ---------------------------------------------------
    cols = st.columns(3)
    if res.current_point:
        cols[0].metric("Current portfolio",
                       format_percent(res.current_point[1]) + " return",
                       format_percent(res.current_point[0]) + " vol", delta_color="off")
    if res.min_vol_point:
        cols[1].metric("Minimum-variance",
                       format_percent(res.min_vol_point[1]) + " return",
                       format_percent(res.min_vol_point[0]) + " vol", delta_color="off")
    if res.max_sharpe_point:
        cols[2].metric("Max risk-adjusted",
                       format_percent(res.max_sharpe_point[1]) + " return",
                       format_percent(res.max_sharpe_point[0]) + " vol", delta_color="off")

    # --- the chart -----------------------------------------------------------
    fig = go.Figure()
    if res.frontier_vol:
        fig.add_trace(go.Scatter(
            x=[v * 100 for v in res.frontier_vol], y=[r * 100 for r in res.frontier_ret],
            mode="lines", name="Efficient frontier", line=dict(width=3)))

    # individual assets
    fig.add_trace(go.Scatter(
        x=(res.asset_vols.values * 100), y=(res.expected_returns.values * 100),
        mode="markers+text", name="Holdings",
        text=list(res.expected_returns.index), textposition="top center",
        marker=dict(size=8, color="#888")))

    def _pt(point, name, symbol, color):
        if point:
            fig.add_trace(go.Scatter(
                x=[point[0] * 100], y=[point[1] * 100], mode="markers", name=name,
                marker=dict(size=14, symbol=symbol, color=color)))

    _pt(res.min_vol_point, "Minimum-variance", "diamond", "#2980b9")
    _pt(res.max_sharpe_point, "Max risk-adjusted", "star", "#27ae60")
    _pt(res.current_point, "Current portfolio", "circle", "#c0392b")

    fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10), height=460,
        xaxis_title="Annualised volatility (%)",
        yaxis_title="Annualised expected return (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, width="stretch")

    # --- optimal weights (informational, not advice) -------------------------
    if res.min_vol_weights or res.max_sharpe_weights:
        with st.expander("Mean-variance optimal weights (illustrative, not advice)"):
            frames = []
            if res.min_vol_weights:
                frames.append(pd.Series(res.min_vol_weights, name="Minimum-variance"))
            if res.max_sharpe_weights:
                frames.append(pd.Series(res.max_sharpe_weights, name="Max risk-adjusted"))
            wdf = (pd.concat(frames, axis=1).fillna(0.0) * 100).round(1)
            wdf.index.name = "Ticker"
            st.dataframe(wdf.reset_index(), width="stretch", hide_index=True)
            st.caption("These reflect the backward-looking CAPM/shrinkage inputs above "
                       "and are shown for comparison only.")
