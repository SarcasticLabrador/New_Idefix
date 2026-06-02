"""Correlation matrix heatmap plus the diversification ratio and average
pairwise correlation."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from analytics import performance as perf
from analytics import diversification as dv
from core.builder import PortfolioContext
from utils.formatting import format_number, format_percent


def render_correlation_matrix(ctx: PortfolioContext) -> None:
    st.subheader("Diversification & correlation")

    return_matrix = perf.reporting_return_matrix(ctx)
    if return_matrix.shape[1] < 2:
        st.info("At least two holdings with overlapping price history are needed "
                "to show correlations.")
        return

    weights = perf.holding_weights(ctx)
    dr = dv.diversification_ratio(return_matrix, weights)
    avg_corr = dv.average_correlation(return_matrix)

    c1, c2 = st.columns(2)
    c1.metric(
        "Diversification ratio", format_number(dr, 2),
        help="Weighted average asset volatility divided by portfolio volatility. "
             "1.0 = no benefit; higher means more diversification.",
    )
    c2.metric(
        "Average pairwise correlation", format_number(avg_corr, 2),
        help="Lower (toward 0 or negative) indicates better diversification.",
    )

    corr = dv.correlation_matrix(return_matrix)
    fig = px.imshow(
        corr, text_auto=".2f", zmin=-1.0, zmax=1.0, aspect="auto",
        color_continuous_scale="RdBu_r",
        labels=dict(color="Correlation"),
    )
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=420)
    st.plotly_chart(fig, width="stretch")

    common = return_matrix.dropna(how="any")
    if not common.empty:
        st.caption(
            f"Correlations use FX-inclusive daily returns in {ctx.market_data.reporting_currency}, "
            f"over the common period from {common.index.min():%d %b %Y}."
        )
