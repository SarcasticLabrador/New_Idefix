"""Risk dashboard: annualised volatility, maximum drawdown, VaR/CVaR, an
underwater (drawdown) chart and a rolling-volatility chart."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics import performance as perf
from analytics import risk
from core.builder import PortfolioContext
from utils.formatting import format_percent, format_date


def render_risk_dashboard(ctx: PortfolioContext, config: dict) -> None:
    st.subheader("Risk profile")

    md = ctx.market_data
    values = ctx.portfolio.historical_value_series(md)
    if values is None or values.empty:
        st.info("Not enough overlapping price history to compute risk metrics.")
        return

    acfg = config.get("analytics", {})
    conf = acfg.get("var_confidence", 0.95)
    ppy = acfg.get("trading_days_per_year", 252)
    roll_window = acfg.get("rolling_window_days", 252)
    conf_pct = int(round(conf * 100))

    def window_metrics(years):
        v = perf.slice_window(values, years)
        r = perf.to_returns(v)
        return {
            "Annualised volatility": format_percent(risk.volatility(r, True, ppy)),
            "Maximum drawdown": format_percent(perf.max_drawdown(v)["max_drawdown"]),
            f"Daily VaR ({conf_pct}%)": format_percent(risk.historical_var(r, conf)),
            f"Daily CVaR ({conf_pct}%)": format_percent(risk.conditional_var(r, conf)),
        }

    m1, m5 = window_metrics(1), window_metrics(5)
    table = pd.DataFrame({
        "Metric": list(m1.keys()),
        "Last 1Y": list(m1.values()),
        "Last 5Y": list(m5.values()),
    })
    st.dataframe(table, width="stretch", hide_index=True)

    # Monthly tail risk over the 5-year window (daily VaR understates horizon risk).
    v5 = perf.slice_window(values, 5)
    monthly_ret = perf.to_returns(v5.resample("ME").last())
    c1, c2 = st.columns(2)
    c1.metric(f"1-month VaR ({conf_pct}%)", format_percent(risk.historical_var(monthly_ret, conf)))
    c2.metric(f"1-month CVaR ({conf_pct}%)", format_percent(risk.conditional_var(monthly_ret, conf)))
    st.caption("Monthly figures are estimated over the last five years; VaR/CVaR "
               "are historical (no distributional assumption).")

    # --- underwater (drawdown) chart -----------------------------------------
    dd = (perf.drawdown_series(v5) * 100.0).rename("Drawdown")
    if not dd.empty:
        dd_df = dd.reset_index()
        dd_df.columns = ["Date", "Drawdown"]
        fig = px.area(dd_df, x="Date", y="Drawdown")
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=260,
                          yaxis_title="Drawdown (%)", xaxis_title=None)
        fig.update_traces(line_color="#c0392b", fillcolor="rgba(192,57,43,0.25)")
        st.markdown("**Drawdown (last 5 years)**")
        st.plotly_chart(fig, width="stretch")

    # --- rolling volatility ---------------------------------------------------
    r_full = perf.to_returns(values)
    rvol = (risk.rolling_volatility(r_full, roll_window, ppy) * 100.0).dropna()
    if not rvol.empty:
        rv_df = rvol.reset_index()
        rv_df.columns = ["Date", "Volatility"]
        fig2 = px.line(rv_df, x="Date", y="Volatility")
        fig2.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=260,
                           yaxis_title="Annualised volatility (%)", xaxis_title=None)
        st.markdown(f"**Rolling {roll_window}-day annualised volatility**")
        st.plotly_chart(fig2, width="stretch")

    # --- worst drawdown details ----------------------------------------------
    d = perf.max_drawdown(values)
    if d.get("max_drawdown") is not None:
        recovered = ("recovered on " + format_date(d["recovery_date"])
                     if d["recovered"] else "not yet recovered")
        st.markdown(
            f"**Worst drawdown:** {format_percent(d['max_drawdown'])} \u2014 "
            f"peaked {format_date(d['peak_date'])}, trough {format_date(d['trough_date'])}, "
            f"{recovered} ({d['duration_days']} days)."
        )
