"""PDF report export via reportlab.

Renders the same sections as markdown_exporter but as a properly-formatted
PDF with reportlab Platypus tables. Accepts the same optional bench/rf args.

NOTE (from reportlab docs): do NOT use Unicode subscript/superscript chars
(e.g. 0x2070-0x2079) in Paragraph text. Use <super>/<sub> XML tags instead.
"""
from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
)

from analytics import performance as perf
from analytics import risk as rsk
from analytics import ratios
from analytics import diversification as dv
from workbench.comparator import summarize_portfolio
from utils.formatting import (
    format_money, format_percent, format_number, pretty_asset_class,
)

# ---------------------------------------------------------------------- palette
_DARK   = colors.HexColor("#2c3e50")
_MID    = colors.HexColor("#2980b9")
_LIGHT  = colors.HexColor("#f4f6f7")
_WHITE  = colors.white
_GREY   = colors.HexColor("#bdc3c7")
_TEXT   = colors.HexColor("#2c3e50")


def _styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle("ReportTitle", parent=s["Title"],
                         fontSize=18, textColor=_DARK, spaceAfter=4))
    s.add(ParagraphStyle("ReportSub",  parent=s["Normal"],
                         fontSize=9,  textColor=colors.HexColor("#7f8c8d"),
                         spaceAfter=10))
    s.add(ParagraphStyle("Sec",        parent=s["Heading2"],
                         fontSize=12, textColor=_MID,
                         spaceBefore=14, spaceAfter=4))
    s.add(ParagraphStyle("Body",       parent=s["Normal"],
                         fontSize=9,  textColor=_TEXT, spaceAfter=3))
    s.add(ParagraphStyle("Note",       parent=s["Normal"],
                         fontSize=8,  textColor=colors.HexColor("#7f8c8d"),
                         spaceAfter=4))
    return s


def _kv_table(rows: list[tuple[str, str]]) -> Table:
    """Two-column key-value table for metric bullet lists."""
    data = [[Paragraph(f"<b>{k}</b>", _styles()["Body"]),
             Paragraph(str(v), _styles()["Body"])]
            for k, v in rows]
    t = Table(data, colWidths=[6.5 * cm, 10.5 * cm], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [_WHITE, _LIGHT]),
        ("GRID",           (0, 0), (-1, -1), 0.3, _GREY),
        ("TOPPADDING",     (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 4),
        ("LEFTPADDING",    (0, 0), (-1, -1), 6),
    ]))
    return t


def _data_table(headers: list[str], rows: list[list[str]],
                col_widths: list[float] | None = None) -> Table:
    """Multi-column data table with a coloured header row."""
    s = _styles()
    head = [Paragraph(f"<b>{h}</b>", ParagraphStyle(
        "TH", parent=s["Body"], textColor=_WHITE)) for h in headers]
    body = [[Paragraph(str(c), s["Body"]) for c in r] for r in rows]
    data = [head] + body
    n = len(headers)
    if col_widths is None:
        page_w = A4[0] - 4 * cm
        col_widths = [page_w / n] * n
    t = Table(data, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  _MID),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [_WHITE, _LIGHT]),
        ("GRID",          (0, 0), (-1, -1), 0.3, _GREY),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
    ]))
    return t


def build_pdf(ctx, config: dict, ai_text: str | None = None,
              bench_series: Optional[pd.Series] = None,
              bench_label: Optional[str] = None,
              rf: Optional[float] = None) -> bytes:
    md   = ctx.market_data
    ccy  = md.reporting_currency
    s    = summarize_portfolio(ctx, config)
    ppy  = config.get("analytics", {}).get("trading_days_per_year", 252)
    conf = config.get("analytics", {}).get("var_confidence", 0.95)

    values  = ctx.portfolio.historical_value_series(md)
    returns = perf.to_returns(values)
    weights = s["weights"]

    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=2*cm, bottomMargin=2*cm,
        leftMargin=2*cm, rightMargin=2*cm,
        title="Portfolio Report",
    )
    el = []

    # ----------------------------------------------------------------- header
    el.append(Paragraph("Portfolio Analysis Report", styles["ReportTitle"]))
    el.append(Paragraph(
        f"Generated: {datetime.now():%Y-%m-%d %H:%M} &nbsp;&middot;&nbsp; "
        f"Reporting currency: {ccy}",
        styles["ReportSub"]))
    el.append(HRFlowable(width="100%", thickness=1, color=_MID, spaceAfter=8))

    # -------------------------------------------------------- portfolio snapshot
    el.append(Paragraph("Portfolio Snapshot", styles["Sec"]))
    snap_kv = [("Total market value", format_money(s["total_value"], ccy)),
               ("Holdings",          str(s["positions"]))]
    if values is not None and not values.empty:
        yrs = round((values.index.max() - values.index.min()).days / 365.25, 1)
        snap_kv.append(("Lookback period", f"{yrs} years"))
    if rf is not None:
        snap_kv.append(("Risk-free rate (^IRX)", format_percent(rf)))
    el.append(_kv_table(snap_kv))
    el.append(Spacer(1, 0.3*cm))

    # Holdings
    vals = ctx.portfolio.current_values(md)
    wts  = ctx.portfolio.weights(md)
    h_rows = [[
        (h.name or h.ticker)[:50],
        format_percent(wts.get(i)) if wts.get(i) is not None else "-",
        format_money(vals.get(i), ccy) if vals.get(i) is not None else "-",
    ] for i, h in enumerate(ctx.portfolio.holdings)]
    el.append(_data_table(
        ["Name", "Weight", f"Market value ({ccy})"],
        h_rows,
        col_widths=[9.5*cm, 3*cm, 4.5*cm],
    ))

    # --------------------------------------------------------- risk metrics
    el.append(Paragraph("Risk Metrics", styles["Sec"]))
    el.append(_kv_table([
        ("Annualised return (historical)", format_percent(s["ann_return"])),
        ("Annualised volatility",          format_percent(s["volatility"])),
        ("Maximum drawdown",               format_percent(s["max_drawdown"])),
    ]))
    el.append(Paragraph(
        "Sharpe and Sortino ratios not shown (no risk-free rate assumption; "
        "see Efficient Frontier for CAPM analysis).",
        styles["Note"]))

    # ------------------------------------------------------------ tail risk
    el.append(Paragraph("Tail Risk", styles["Sec"]))
    tail_rows = []
    for c in (0.95, 0.99):
        var  = rsk.historical_var(returns, c)
        cvar = rsk.conditional_var(returns, c)
        tail_rows.append([
            f"{int(c*100)}%",
            format_percent(-var)  if var  is not None else "-",
            format_percent(-cvar) if cvar is not None else "-",
        ])
    el.append(_data_table(
        ["Confidence", "VaR (daily)", "CVaR (daily)"],
        tail_rows,
        col_widths=[4*cm, 6.5*cm, 6.5*cm],
    ))

    # -------------------------------------------------- benchmark comparison
    el.append(Paragraph("Benchmark Comparison", styles["Sec"]))
    if bench_series is not None and not bench_series.empty:
        port_ret  = perf.to_returns(values)
        bench_ret = perf.to_returns(bench_series)
        ar  = ratios.active_return(port_ret, bench_ret, True, ppy)
        te  = ratios.tracking_error(port_ret, bench_ret, True, ppy)
        ir  = ratios.information_ratio(port_ret, bench_ret, ppy)
        bt  = ratios.beta(port_ret, bench_ret)
        el.append(_kv_table([
            ("Benchmark",                    bench_label or "N/A"),
            ("Benchmark-relative return",    format_percent(ar)),
            ("Beta",                         format_number(bt)),
            ("Tracking error",               format_percent(te)),
            ("Information ratio",            format_number(ir)),
        ]))
    else:
        el.append(Paragraph(
            "No benchmark set. Select a benchmark on the Risk and Analytics page.",
            styles["Note"]))

    # --------------------------------------------------------- diversification
    el.append(Paragraph("Diversification", styles["Sec"]))
    w_eff  = dv.effective_n(weights)
    rm     = perf.reporting_return_matrix(ctx)
    dr     = dv.diversification_ratio(rm, weights)
    div_kv = []
    if w_eff is not None:
        div_kv.append(("Effective number of bets",
                        f"{format_number(w_eff, 1)} / {s['positions']}"))
    if dr is not None:
        div_kv.append(("Diversification ratio",
                        f"{format_number(dr, 2)} "
                        "(weighted avg. vol / portfolio vol; >= 1, higher = better)"))
    if div_kv:
        el.append(_kv_table(div_kv))

    # ------------------------------------------------------- currency exposure
    el.append(Paragraph("Currency Exposure", styles["Sec"]))
    ccy_raw   = ctx.portfolio.currency_breakdown(md)
    ccy_total = sum(ccy_raw.values()) or 1.0
    ccy_rows  = [[cur, format_percent(v / ccy_total)]
                 for cur, v in sorted(ccy_raw.items(), key=lambda x: -x[1])]
    el.append(_data_table(["Currency", "Weight"], ccy_rows,
                          col_widths=[4*cm, 13*cm]))

    # ------------------------------------------------------- asset-class breakdown
    el.append(Paragraph("Asset-class Breakdown", styles["Sec"]))
    el.append(Paragraph(
        "Factor exposure (Fama-French) is not implemented in this version.",
        styles["Note"]))
    ac_raw   = ctx.portfolio.asset_class_breakdown(md)
    ac_total = sum(ac_raw.values()) or 1.0
    ac_rows  = [[pretty_asset_class(ac), format_percent(v / ac_total)]
                for ac, v in sorted(ac_raw.items(), key=lambda x: -x[1])]
    el.append(_data_table(["Asset class", "Weight"], ac_rows,
                          col_widths=[5*cm, 12*cm]))

    # --------------------------------------------------------------- ai text
    if ai_text:
        el.append(Paragraph("AI Summary", styles["Sec"]))
        for para in ai_text.split("\n"):
            para = para.strip().lstrip("# ")
            if para:
                el.append(Paragraph(para.replace("**", ""), styles["Body"]))
        el.append(Paragraph("AI-generated; not financial advice.", styles["Note"]))

    # ----------------------------------------------------------------- footer
    el.append(HRFlowable(width="100%", thickness=0.5, color=_GREY, spaceBefore=14))
    el.append(Paragraph(
        "Data from Yahoo Finance. Figures are estimated/reconstructed and "
        "illustrative; not investment advice.",
        styles["Note"]))

    doc.build(el)
    return buf.getvalue()
