"""Scenario analysis UI: named historical stress tests and a custom shock tool."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics import scenarios as sc
from utils.formatting import format_money, format_percent, pretty_asset_class


def render_scenario_panel(ctx, scenarios: list) -> None:
    st.subheader("Stress testing")
    ccy = ctx.market_data.reporting_currency

    tab_named, tab_custom = st.tabs(["Historical scenarios", "Custom shock"])

    with tab_named:
        if not scenarios:
            st.info("No scenarios are defined.")
        else:
            names = [s["name"] for s in scenarios]
            chosen = st.selectbox("Scenario", names)
            scenario = next(s for s in scenarios if s["name"] == chosen)
            if scenario.get("description"):
                st.caption(scenario["description"])

            shocks = scenario.get("shocks", {})
            shock_df = pd.DataFrame(
                [{"Asset class": pretty_asset_class(k), "Shock": v} for k, v in shocks.items()])
            st.dataframe(
                shock_df, width="stretch", hide_index=True,
                column_config={"Shock": st.column_config.NumberColumn(format="%.0f%%")},
            )
            st.caption("Stylised, approximate moves \u2014 illustrative, not a forecast.")
            if st.button("Apply scenario", type="primary"):
                _render_result(sc.apply_shock(ctx, shocks), ccy)

    with tab_custom:
        st.caption("Set a return shock for each asset class in your portfolio.")
        present = sc.present_asset_classes(ctx)
        if not present:
            st.info("No valued holdings to shock.")
        else:
            shocks = {}
            cols = st.columns(min(3, len(present)))
            for i, ac in enumerate(present):
                pct = cols[i % len(cols)].number_input(
                    pretty_asset_class(ac) + " (%)", value=0.0, step=5.0, key=f"shock_{ac}")
                shocks[ac] = pct / 100.0
            if st.button("Apply custom shock", type="primary"):
                _render_result(sc.apply_shock(ctx, shocks), ccy)


def _render_result(result: dict, ccy: str) -> None:
    before = result["before_total"]
    after = result["after_total"]
    change = result["total_change"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Current value", format_money(before, ccy))
    c2.metric("Stressed value", format_money(after, ccy))
    c3.metric("Impact", format_money(change, ccy),
              delta=format_percent(result["total_change_pct"]))

    rows = result["by_asset_class"]
    if not rows:
        return

    # Before/after by asset class.
    bar_rows = []
    for r in rows:
        label = pretty_asset_class(r["asset_class"])
        bar_rows.append({"Asset class": label, "When": "Current", "Value": r["before"]})
        bar_rows.append({"Asset class": label, "When": "Stressed", "Value": r["after"]})
    fig = px.bar(pd.DataFrame(bar_rows), x="Asset class", y="Value", color="When",
                 barmode="group")
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320,
                      yaxis_title=f"Value ({ccy})", xaxis_title=None,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    st.plotly_chart(fig, width="stretch")

    # Breakdown table.
    table = pd.DataFrame([{
        "Asset class": pretty_asset_class(r["asset_class"]),
        "Shock": format_percent(r["shock"]),
        f"Current ({ccy})": format_money(r["before"], ccy),
        f"Stressed ({ccy})": format_money(r["after"], ccy),
        "Impact": format_money(r["change"], ccy),
    } for r in rows])
    st.dataframe(table, width="stretch", hide_index=True)
