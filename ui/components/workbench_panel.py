"""Workbench: adjust target weights, add positions, and compare to the current
portfolio. The modified portfolio is built through the same pipeline as the
original (value-type holdings = weight x current total), so every analytic
applies to it unchanged."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.builder import build_portfolio_context
from workbench import rebalancer
from ui.components.comparison_panel import render_comparison_panel


def render_workbench_panel(ctx, config, fetcher, resolver, proxy_map, reporting_ccy) -> None:
    st.subheader("Adjust the portfolio")
    st.caption(
        "Edit target weights below. Weights are scaled to total 100%, so leaving "
        "existing weights as they are and adding a new position reduces the others "
        "proportionally (pro-rata). To set exact allocations, edit the weights so "
        "they add to 100% yourself. Set a weight to 0 to drop a position."
    )

    current_pct = rebalancer.current_weights_pct(ctx)
    names = {h.ticker: (h.name or h.ticker) for h in ctx.portfolio.holdings}

    rows = [{"Ticker": t, "Name": names.get(t, t), "Target %": current_pct[t]}
            for t in current_pct]
    held = set(current_pct)
    for t in st.session_state.get("wb_new_tickers", []):
        if t not in held:
            rows.append({"Ticker": t, "Name": "(new)", "Target %": 5.0})
    base_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        {"Ticker": [], "Name": [], "Target %": []})

    edited = st.data_editor(
        base_df, num_rows="dynamic", width="stretch", hide_index=True,
        key="wb_editor",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", help="ISIN or ticker"),
            "Name": st.column_config.TextColumn("Name", disabled=True),
            "Target %": st.column_config.NumberColumn("Target %", min_value=0.0, step=1.0,
                                                      format="%.2f"),
        },
    )

    entered_total = float(pd.to_numeric(edited["Target %"], errors="coerce").fillna(0).sum())
    st.caption(f"Entered weights total {entered_total:.1f}% "
               + ("(will be used as-is)" if abs(entered_total - 100) < 0.5
                  else "(will be scaled to 100%)."))

    if st.button("Compare with current", type="primary"):
        entered = {}
        for _, r in edited.iterrows():
            tk = str(r.get("Ticker") or "").strip()
            wt = r.get("Target %")
            if tk and wt is not None and not pd.isna(wt) and float(wt) > 0:
                entered[tk] = entered.get(tk, 0.0) + float(wt)

        target = rebalancer.target_weights(entered)
        if not target:
            st.warning("Enter at least one positive target weight.")
        else:
            total_value = ctx.portfolio.total_value(ctx.market_data)
            records = [{"identifier": t, "value": w * total_value} for t, w in target.items()]
            try:
                with st.spinner("Building the modified portfolio..."):
                    modified = build_portfolio_context(
                        records, reporting_currency=reporting_ccy,
                        fetcher=fetcher, resolver=resolver, proxy_map=proxy_map)
                st.session_state["wb_modified_ctx"] = modified
            except Exception as exc:
                st.error(f"Could not build the modified portfolio: {exc}")

    modified = st.session_state.get("wb_modified_ctx")
    if modified is not None:
        if modified.diagnostics:
            st.warning("Note on the modified portfolio:\n\n- "
                       + "\n- ".join(modified.diagnostics))
        st.divider()
        render_comparison_panel(ctx, modified, config)
        st.divider()
        col1, col2 = st.columns(2)
        if col1.button("Use modified as current portfolio"):
            st.session_state["portfolio_ctx"] = modified
            st.session_state.pop("wb_modified_ctx", None)
            st.session_state.pop("wb_new_tickers", None)
            st.toast("Modified portfolio is now the active portfolio.")
            st.rerun()
        if col2.button("Discard modification"):
            st.session_state.pop("wb_modified_ctx", None)
            st.rerun()
