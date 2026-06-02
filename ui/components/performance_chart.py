"""Portfolio value development over (up to) the last five years.

The series is reconstructed by core.portfolio assuming constant unit holdings
over the window - surfaced here as a caption so the assumption is explicit.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.builder import PortfolioContext
from utils.formatting import format_money, format_percent

_DISPLAY_YEARS = 5


def render_performance_chart(ctx: PortfolioContext) -> None:
    st.subheader("Portfolio value development")
    pf = ctx.portfolio
    md = ctx.market_data
    ccy = md.reporting_currency

    series = pf.historical_value_series(md)
    if series is None or series.empty:
        st.info(
            "Not enough overlapping price history to reconstruct the portfolio's "
            "value. This usually means one or more holdings lack sufficient data."
        )
        return

    # Trim to the last five years for display (longer history is kept for
    # Monte Carlo in a later phase).
    cutoff = series.index.max() - pd.DateOffset(years=_DISPLAY_YEARS)
    windowed = series[series.index >= cutoff]
    if windowed.empty:
        windowed = series

    start_val, end_val = float(windowed.iloc[0]), float(windowed.iloc[-1])
    total_return = (end_val / start_val - 1.0) if start_val else None

    c1, c2, c3 = st.columns(3)
    c1.metric("Start value", format_money(start_val, ccy))
    c2.metric("Latest value", format_money(end_val, ccy))
    c3.metric("Return over window", format_percent(total_return) if total_return is not None else "-")

    plot_df = windowed.rename("Value").reset_index()
    plot_df.columns = ["Date", "Value"]
    fig = px.line(plot_df, x="Date", y="Value")
    fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10), height=360,
        yaxis_title=f"Value ({ccy})", xaxis_title=None,
    )
    st.plotly_chart(fig, width='stretch')

    st.caption(
        f"Reconstructed from up to {_DISPLAY_YEARS} years of adjusted prices, "
        "assuming current unit holdings were held throughout. The series begins "
        "at the latest common start date across your holdings."
    )
