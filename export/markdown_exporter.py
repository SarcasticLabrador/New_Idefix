"""Generate a structured markdown report from a portfolio context.

The layout follows the reference format from the user's earlier tool:
  Portfolio Snapshot > Risk Metrics > Tail Risk > Benchmark Comparison >
  Diversification > Currency Exposure > Asset-class Exposure.

Sharpe and Sortino ratios are intentionally omitted (no risk-free assumption).
Factor exposure is replaced with asset-class breakdown (Fama-French not
implemented). Both omissions are noted inline.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd

from analytics import performance as perf
from analytics import risk as rsk
from analytics import ratios
from analytics import diversification as dv
from workbench.comparator import summarize_portfolio
from utils.formatting import format_money, format_percent, format_number, pretty_asset_class


def build_report_markdown(ctx, config: dict,
                          bench_series: Optional[pd.Series] = None,
                          bench_label: Optional[str] = None,
                          rf: Optional[float] = None) -> str:
    md = ctx.market_data
    ccy = md.reporting_currency
    s = summarize_portfolio(ctx, config)
    ppy = config.get("analytics", {}).get("trading_days_per_year", 252)
    conf = config.get("analytics", {}).get("var_confidence", 0.95)

    values = ctx.portfolio.historical_value_series(md)
    returns = perf.to_returns(values)
    weights = s["weights"]
    w_holdings = dv.effective_n(weights)

    lines: list[str] = []

    # ----------------------------------------------------------------- header
    lines.append("# Portfolio Analysis Report")
    lines.append(f"*Generated: {datetime.now():%Y-%m-%d %H:%M}*")
    lines.append("")

    # -------------------------------------------------------- portfolio snapshot
    lines.append("## Portfolio Snapshot")
    lines.append(f"- **Total market value:** {format_money(s['total_value'], ccy)}")
    lines.append(f"- **Holdings:** {s['positions']}")
    if values is not None and not values.empty:
        yrs = round((values.index.max() - values.index.min()).days / 365.25, 1)
        lines.append(f"- **Lookback period:** {yrs} years")
    if rf is not None:
        lines.append(f"- **Risk-free rate (^IRX):** {format_percent(rf)}")
    lines.append("")

    # Holdings table
    vals = ctx.portfolio.current_values(md)
    wts = ctx.portfolio.weights(md)
    lines.append("| Name | Weight | Market Value |")
    lines.append("|------|--------|-------------|")
    for i, h in enumerate(ctx.portfolio.holdings):
        name = (h.name or h.ticker)[:55]
        w_str = format_percent(wts.get(i)) if wts.get(i) is not None else "-"
        v_str = format_money(vals.get(i), ccy) if vals.get(i) is not None else "-"
        lines.append(f"| {name} | {w_str} | {v_str} |")
    lines.append("")

    # --------------------------------------------------------- risk metrics
    lines.append("## Risk Metrics")
    lines.append(f"- **Annualised return (historical):** {format_percent(s['ann_return'])}")
    lines.append(f"- **Annualised volatility:** {format_percent(s['volatility'])}")
    lines.append(f"- **Maximum drawdown:** {format_percent(s['max_drawdown'])}")
    lines.append("- *Sharpe and Sortino ratios not shown (no risk-free rate assumption "
                 "used in this app; see Efficient Frontier for CAPM analysis).*")
    lines.append("")

    # ------------------------------------------------------------ tail risk
    lines.append("## Tail Risk")
    lines.append("| Confidence | VaR (daily) | CVaR (daily) |")
    lines.append("|------------|-------------|--------------|")
    for c in (0.95, 0.99):
        var = rsk.historical_var(returns, c)
        cvar = rsk.conditional_var(returns, c)
        lines.append(f"| {int(c*100)}% "
                     f"| {format_percent(-var) if var is not None else '-'} "
                     f"| {format_percent(-cvar) if cvar is not None else '-'} |")
    lines.append("")

    # -------------------------------------------------- benchmark comparison
    lines.append("## Benchmark Comparison")
    if bench_series is not None and not bench_series.empty:
        port_ret = perf.to_returns(values)
        bench_ret = perf.to_returns(bench_series)
        ar = ratios.active_return(port_ret, bench_ret, True, ppy)
        te = ratios.tracking_error(port_ret, bench_ret, True, ppy)
        ir = ratios.information_ratio(port_ret, bench_ret, ppy)
        bt = ratios.beta(port_ret, bench_ret)
        lines.append(f"- **Benchmark:** {bench_label or 'N/A'}")
        lines.append(f"- **Benchmark-relative return (alpha):** {format_percent(ar)}")
        lines.append(f"- **Beta:** {format_number(bt)}")
        lines.append(f"- **Tracking error:** {format_percent(te)}")
        lines.append(f"- **Information ratio:** {format_number(ir)}")
    else:
        lines.append("*No benchmark set. Select a benchmark on the Risk & Analytics page.*")
    lines.append("")

    # --------------------------------------------------------- diversification
    rm = perf.reporting_return_matrix(ctx)
    div_ratio = dv.diversification_ratio(rm, weights)
    lines.append("## Diversification")
    if w_holdings is not None:
        lines.append(f"- **Effective number of bets:** "
                     f"{format_number(w_holdings, 1)} / {s['positions']}")
    if div_ratio is not None:
        lines.append(f"- **Diversification ratio:** {format_number(div_ratio, 2)} "
                     f"*(weighted avg. vol / portfolio vol; >= 1, higher = better)*")
    lines.append("")

    # ------------------------------------------------------- currency exposure
    ccy_raw = ctx.portfolio.currency_breakdown(md)
    total_ccy = sum(ccy_raw.values()) or 1.0
    lines.append("## Currency Exposure")
    for cur, val in sorted(ccy_raw.items(), key=lambda x: -x[1]):
        lines.append(f"- **{cur}:** {format_percent(val / total_ccy)}")
    lines.append("")

    # ------------------------------------------------------- asset-class breakdown
    # (Replaces Factor Exposure from earlier tool - Fama-French not implemented)
    ac_raw = ctx.portfolio.asset_class_breakdown(md)
    ac_total = sum(ac_raw.values()) or 1.0
    lines.append("## Asset-class Breakdown")
    lines.append("*Factor exposure (Fama-French) is not implemented in this version.*")
    lines.append("")
    lines.append("| Asset class | Weight |")
    lines.append("|-------------|--------|")
    for ac, val in sorted(ac_raw.items(), key=lambda x: -x[1]):
        lines.append(f"| {pretty_asset_class(ac)} | {format_percent(val / ac_total)} |")
    lines.append("")

    lines.append("---")
    lines.append("*Data from Yahoo Finance. Figures are estimated/reconstructed and "
                 "illustrative; not investment advice.*")

    return "\n".join(lines)
