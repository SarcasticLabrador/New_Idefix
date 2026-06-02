"""Portfolio overview: headline value, holdings table, and the currency and
asset-class breakdowns (descriptive, with donut charts)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.builder import PortfolioContext
from utils.formatting import format_money, pretty_asset_class

_DONUT_HOLE = 0.55


def render_overview(ctx: PortfolioContext) -> None:
    pf = ctx.portfolio
    md = ctx.market_data
    ccy = md.reporting_currency

    if ctx.diagnostics:
        st.warning("Some holdings need attention:\n\n- " + "\n- ".join(ctx.diagnostics))

    values = pf.current_values(md)
    weights = pf.weights(md)
    total = pf.total_value(md)
    valued = sum(1 for v in values.values() if v is not None)

    # --- headline metrics ----------------------------------------------------
    c1, c2, c3 = st.columns(3)
    c1.metric("Total portfolio value", format_money(total, ccy))
    c2.metric("Positions", str(len(pf.holdings)))
    c3.metric("Valued positions", f"{valued} / {len(pf.holdings)}")

    # --- holdings table ------------------------------------------------------
    rows = []
    for i, h in enumerate(pf.holdings):
        rows.append({
            "Identifier": h.identifier,
            "Name": h.name or h.ticker,
            "Ticker": h.ticker,
            "Type": h.wrapper_type or "-",
            "Asset class": pretty_asset_class(h.asset_class),
            "Currency": h.native_currency or ccy,
            f"Value ({ccy})": values[i],
            "Weight": (weights[i] * 100.0) if weights[i] is not None else None,
        })
    table = pd.DataFrame(rows)
    st.dataframe(
        table, width='stretch', hide_index=True,
        column_config={
            f"Value ({ccy})": st.column_config.NumberColumn(format="%.0f"),
            "Weight": st.column_config.NumberColumn("Weight", format="%.1f%%"),
        },
    )

    # --- breakdowns ----------------------------------------------------------
    left, right = st.columns(2)
    with left:
        st.markdown("**Split by currency**")
        _donut(pf.currency_breakdown(md), ccy)
    with right:
        st.markdown("**Split by asset class**")
        ac = {pretty_asset_class(k): v for k, v in pf.asset_class_breakdown(md).items()}
        _donut(ac, ccy)


def _donut(breakdown: dict, ccy: str) -> None:
    if not breakdown:
        st.info("Nothing to display yet.")
        return
    data = (
        pd.DataFrame({"label": list(breakdown.keys()), "value": list(breakdown.values())})
        .sort_values("value", ascending=False)
    )
    fig = px.pie(data, names="label", values="value", hole=_DONUT_HOLE)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=300,
    )
    st.plotly_chart(fig, width='stretch')

    data["share"] = data["value"] / data["value"].sum()
    data_display = data.assign(
        value=data["value"].map(lambda v: format_money(v, ccy)),
        share=(data["share"] * 100).map(lambda s: f"{s:.1f}%"),
    ).rename(columns={"label": "", "value": f"Value ({ccy})", "share": "Share"})
    st.dataframe(data_display, width='stretch', hide_index=True)
