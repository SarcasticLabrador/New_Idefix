"""Benchmark comparison panel: tracking error, benchmark-relative (active)
return, information ratio and beta, plus a rebased growth chart."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import performance as perf
from analytics import ratios
from core.builder import PortfolioContext
from utils.formatting import format_percent, format_number


def render_ratios_panel(ctx: PortfolioContext, benchmark_series, benchmark_label: str,
                        config: dict) -> None:
    md = ctx.market_data
    if benchmark_series is None or len(benchmark_series) == 0:
        st.info("Enter a valid benchmark ticker above to see relative metrics.")
        return

    port_v = ctx.portfolio.historical_value_series(md)
    if port_v is None or port_v.empty:
        st.info("Not enough portfolio history to compare against a benchmark.")
        return

    ppy = config.get("analytics", {}).get("trading_days_per_year", 252)

    def window_metrics(years):
        pr = perf.to_returns(perf.slice_window(port_v, years))
        br = perf.to_returns(perf.slice_window(benchmark_series, years))
        return {
            "Benchmark-relative return (ann.)": format_percent(ratios.active_return(pr, br, True, ppy)),
            "Tracking error (ann.)": format_percent(ratios.tracking_error(pr, br, True, ppy)),
            "Information ratio": format_number(ratios.information_ratio(pr, br, ppy)),
            "Beta to benchmark": format_number(ratios.beta(pr, br)),
        }

    m1, m5 = window_metrics(1), window_metrics(5)
    table = pd.DataFrame({
        "Metric": list(m1.keys()),
        "Last 1Y": list(m1.values()),
        "Last 5Y": list(m5.values()),
    })
    st.dataframe(table, width="stretch", hide_index=True)

    # --- rebased growth comparison (last 5 years) ----------------------------
    pr5 = perf.to_returns(perf.slice_window(port_v, 5))
    br5 = perf.to_returns(perf.slice_window(benchmark_series, 5))
    gp, gb = ratios.growth_of_100(pr5, br5)
    if not gp.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=gp.index, y=gp.values, name="Portfolio"))
        fig.add_trace(go.Scatter(x=gb.index, y=gb.values, name=f"Benchmark ({benchmark_label})"))
        fig.update_layout(
            margin=dict(t=10, b=10, l=10, r=10), height=320,
            yaxis_title="Rebased to 100", xaxis_title=None,
            legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        )
        st.markdown("**Portfolio vs benchmark (rebased to 100, last 5 years)**")
        st.plotly_chart(fig, width="stretch")

    st.caption(
        f"Compared against {benchmark_label}, converted to {md.reporting_currency}. "
        "No risk-free rate is used, so these are pure benchmark-relative measures."
    )
