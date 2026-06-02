"""Before/after comparison between the current and a modified portfolio."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import performance as perf
from workbench.comparator import summarize_portfolio, METRIC_SPECS
from workbench.rebalancer import weight_changes
from utils.formatting import format_money, format_percent, format_number


def _fmt(value, kind, ccy):
    if value is None:
        return "-"
    if kind == "money":
        return format_money(value, ccy)
    if kind == "percent":
        return format_percent(value)
    if kind == "int":
        return str(int(value))
    return format_number(value, 2)


def _fmt_change(before, after, kind, ccy):
    if before is None or after is None:
        return "-"
    delta = after - before
    sign = "+" if delta >= 0 else "\u2212"
    mag = abs(delta)
    if kind == "money":
        return f"{sign}{format_money(mag, ccy)}"
    if kind == "percent":
        return f"{sign}{mag * 100:.1f} pp"   # percentage points
    if kind == "int":
        return f"{sign}{int(mag)}"
    return f"{sign}{format_number(mag, 2)}"


def render_comparison_panel(before_ctx, after_ctx, config: dict) -> None:
    st.subheader("Before / after comparison")
    ccy = before_ctx.market_data.reporting_currency
    b = summarize_portfolio(before_ctx, config)
    a = summarize_portfolio(after_ctx, config)

    # --- metric table --------------------------------------------------------
    rows = []
    for key, label, kind in METRIC_SPECS:
        rows.append({
            "Metric": label,
            "Current": _fmt(b.get(key), kind, ccy),
            "Modified": _fmt(a.get(key), kind, ccy),
            "Change": _fmt_change(b.get(key), a.get(key), kind, ccy),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # --- asset-class allocation shift ----------------------------------------
    labels = sorted(set(b["asset_class"]) | set(a["asset_class"]))
    alloc_rows = []
    for lab in labels:
        alloc_rows.append({"Asset class": lab, "When": "Current",
                           "Weight": b["asset_class"].get(lab, 0.0) * 100})
        alloc_rows.append({"Asset class": lab, "When": "Modified",
                           "Weight": a["asset_class"].get(lab, 0.0) * 100})
    if alloc_rows:
        fig = px.bar(pd.DataFrame(alloc_rows), x="Asset class", y="Weight",
                     color="When", barmode="group")
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300,
                          yaxis_title="Weight (%)", xaxis_title=None,
                          legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
        st.markdown("**Allocation by asset class**")
        st.plotly_chart(fig, width="stretch")

    # --- per-ticker weight changes -------------------------------------------
    changes = weight_changes(b["weights"], a["weights"])
    wc = pd.DataFrame(
        [{"Ticker": t, "Current": cw * 100, "Modified": tw * 100, "Change": (tw - cw) * 100}
         for t, cw, tw in changes])
    st.markdown("**Position weights**")
    st.dataframe(
        wc, width="stretch", hide_index=True,
        column_config={
            "Current": st.column_config.NumberColumn(format="%.1f%%"),
            "Modified": st.column_config.NumberColumn(format="%.1f%%"),
            "Change": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )

    # --- rebased history comparison ------------------------------------------
    hb = perf.slice_window(b["history"], 5)
    ha = perf.slice_window(a["history"], 5)
    if hb is not None and ha is not None and not hb.empty and not ha.empty:
        joined = pd.concat([hb.rename("Current"), ha.rename("Modified")],
                           axis=1, join="inner").dropna()
        if not joined.empty:
            rebased = joined / joined.iloc[0] * 100.0
            fig2 = go.Figure()
            for col, color in (("Current", "#34495e"), ("Modified", "#c0392b")):
                fig2.add_trace(go.Scatter(x=rebased.index, y=rebased[col],
                                          mode="lines", name=col, line=dict(color=color)))
            fig2.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320,
                               yaxis_title="Rebased to 100", xaxis_title=None,
                               legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
            st.markdown("**Reconstructed history (rebased, last 5 years)**")
            st.plotly_chart(fig2, width="stretch")
            st.caption("Both lines assume the respective allocations were held throughout "
                       "the window; the modified line is a what-if, not actual history.")
