"""Export (markdown/PDF) and session-based save & compare."""
from __future__ import annotations

import streamlit as st

from core.builder import build_benchmark_series
from export.csv_exporter import holdings_csv, metrics_csv
from export.markdown_exporter import build_report_markdown
from export.pdf_exporter import build_pdf
from ui.components.ai_report import _portfolio_hash
from ui.components.comparison_panel import render_comparison_panel
from utils.validation import looks_like_ticker


def _get_bench_rf(config, fetcher, reporting_ccy):
    """Fetch benchmark series and risk-free rate from cached sources."""
    bench_ticker = st.session_state.get("bench_ticker",
                                         config.get("benchmark", {}).get("default_ticker", "URTH"))
    bench_series, bench_label = None, bench_ticker.upper()
    if bench_ticker and looks_like_ticker(bench_ticker):
        try:
            bench_series, _ = build_benchmark_series(
                bench_ticker, reporting_currency=reporting_ccy, fetcher=fetcher)
        except Exception:
            bench_series = None

    rf = None
    rf_ticker = config.get("benchmark", {}).get("risk_free_ticker", "^IRX")
    try:
        rf = fetcher.fetch_risk_free(rf_ticker)
    except Exception:
        rf = None

    return bench_series, bench_label, rf


def render_export_panel(ctx, config: dict, fetcher=None, reporting_ccy: str = "CHF") -> None:
    st.subheader("Export")
    st.caption(
        "Download a markdown report (mirroring the PDF structure), a "
        "formatted PDF, or raw CSV files."
    )

    # Fetch bench/rf once per render (disk-cached, fast).
    bench_series, bench_label, rf = (
        _get_bench_rf(config, fetcher, reporting_ccy)
        if fetcher is not None else (None, None, None)
    )
    ai_text = st.session_state.get(f"ai_report_{_portfolio_hash(ctx)}")

    # Build exports.
    md_text = build_report_markdown(ctx, config, bench_series, bench_label, rf)

    try:
        pdf_bytes = build_pdf(ctx, config, ai_text=ai_text,
                              bench_series=bench_series,
                              bench_label=bench_label, rf=rf)
        pdf_ok = True
    except Exception as exc:
        pdf_bytes, pdf_ok, pdf_err = None, False, str(exc)

    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Report (Markdown)", md_text,
                       file_name="portfolio_report.md", mime="text/markdown",
                       width="stretch")
    if pdf_ok:
        c2.download_button("Report (PDF)", pdf_bytes,
                           file_name="portfolio_report.pdf",
                           mime="application/pdf", width="stretch")
    else:
        c2.caption(f"PDF error: {pdf_err}")
    c3.download_button("Holdings (CSV)", holdings_csv(ctx),
                       file_name="holdings.csv", mime="text/csv",
                       width="stretch")
    c4.download_button("Metrics (CSV)", metrics_csv(ctx, config),
                       file_name="metrics.csv", mime="text/csv",
                       width="stretch")

    if bench_series is None and fetcher is not None:
        st.caption(
            "Benchmark section will be blank - set a benchmark on the "
            "Risk & Analytics page to include it in the report."
        )


def render_save_compare(ctx, config: dict) -> None:
    st.subheader("Save & compare versions")
    st.caption(
        "Saved versions live in this browser session only (cleared when you "
        "close the app). Use export for a permanent copy."
    )

    saved = st.session_state.setdefault("saved_versions", {})

    c1, c2 = st.columns([3, 1])
    name = c1.text_input("Version name", value=f"Version {len(saved) + 1}",
                         label_visibility="collapsed", placeholder="Version name")
    if c2.button("Save current", width="stretch"):
        if name:
            saved[name] = ctx
            st.toast(f"Saved '{name}'.")

    if not saved:
        st.info("No saved versions yet. Save the current portfolio to compare later.")
        return

    options = ["Current portfolio"] + list(saved.keys())
    c3, c4 = st.columns(2)
    a = c3.selectbox("Compare", options, index=0)
    b = c4.selectbox("with",    options, index=min(1, len(options) - 1))

    def _resolve(label):
        return ctx if label == "Current portfolio" else saved[label]

    if a == b:
        st.caption("Pick two different versions to compare.")
    elif st.button("Compare versions", type="primary"):
        render_comparison_panel(_resolve(a), _resolve(b), config)
