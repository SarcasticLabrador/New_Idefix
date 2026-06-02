"""Portfolio Analytics - Streamlit entry point.

Deliberately thin: it loads configuration, constructs the long-lived core
resources (cache, fetcher, resolver, proxy map), handles navigation, and wires
the page components together. All real logic lives in core/ and ui/.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

import streamlit as st
import yaml

from core.cache_manager import CacheManager
from core.fetcher import DataFetcher
from core.resolver import SecurityResolver
from core.classifier import load_proxy_map
from core.builder import build_portfolio_context, build_benchmark_series

from ui.layout import setup_page, render_sidebar, render_coverage_notice, section_title
from ui.components.portfolio_input import render_portfolio_input
from ui.components.overview import render_overview
from ui.components.performance_chart import render_performance_chart
from ui.components.risk_dashboard import render_risk_dashboard
from ui.components.ratios_panel import render_ratios_panel
from ui.components.correlation_matrix import render_correlation_matrix
from ui.components.frontier_chart import render_frontier_chart
from ui.components.monte_carlo_chart import render_monte_carlo
from ui.components.search_panel import render_search_panel
from ui.components.workbench_panel import render_workbench_panel
from ui.components.scenario_panel import render_scenario_panel
from ui.components.ai_report import render_ai_report
from ui.components.export_panel import render_export_panel, render_save_compare
from workbench.search import load_universe
from analytics.scenarios import load_scenarios
from utils.validation import looks_like_ticker

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.yaml"
PROXY_MAP_PATH = ROOT / "data" / "proxy_map.yaml"
UNIVERSE_PATH = ROOT / "data" / "universe.csv"
SCENARIOS_PATH = ROOT / "data" / "scenarios.yaml"


@st.cache_data
def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@st.cache_data
def _proxy_map() -> dict:
    return load_proxy_map(PROXY_MAP_PATH)


@st.cache_data
def _universe():
    return load_universe(UNIVERSE_PATH)


@st.cache_data
def _scenarios():
    return load_scenarios(SCENARIOS_PATH)


@st.cache_resource
def get_resources(config: dict):
    """Construct the long-lived core objects once per session."""
    cache_cfg = config.get("cache", {})
    fetch_cfg = config.get("fetch", {})
    cache = CacheManager(
        base_dir=ROOT / cache_cfg.get("directory", "cache"),
        price_ttl_hours=cache_cfg.get("price_ttl_hours", 24),
        metadata_ttl_days=cache_cfg.get("metadata_ttl_days", 7),
        resolution_ttl_days=cache_cfg.get("resolution_ttl_days", 30),
    )
    fetcher = DataFetcher(
        cache,
        history_years=fetch_cfg.get("history_years", 10),
        max_batch_size=fetch_cfg.get("max_batch_size", 50),
    )
    resolver = SecurityResolver(cache, openfigi_api_key=fetch_cfg.get("openfigi_api_key"))
    return cache, fetcher, resolver


def main() -> None:
    setup_page()
    config = load_config()
    cache, fetcher, resolver = get_resources(config)
    reporting_ccy = config.get("reporting", {}).get("currency", "CHF")

    section = render_sidebar(config)

    # Handle the sidebar "clear cache" action.
    if st.session_state.pop("_clear_cache", False):
        cache.clear()
        st.session_state.pop("portfolio_ctx", None)
        st.toast("Cached market data cleared.")

    if section == "Portfolio & Overview":
        _overview_page(config, fetcher, resolver, reporting_ccy)
    elif section == "Risk & Analytics":
        _risk_page(config, fetcher, reporting_ccy)
    elif section == "Efficient Frontier":
        _frontier_page(config, fetcher, reporting_ccy)
    elif section == "Monte Carlo":
        _monte_carlo_page(config, fetcher)
    elif section == "Workbench":
        _workbench_page(config, fetcher, resolver, reporting_ccy)
    elif section == "Scenarios":
        _scenarios_page()
    elif section == "Report & Export":
        _report_export_page(config, fetcher, reporting_ccy)
    else:
        section_title(section, "This section is part of a later build phase.")


def _overview_page(config, fetcher, resolver, reporting_ccy) -> None:
    section_title(
        "Portfolio & Overview",
        "Enter your holdings to see current value, allocation and history.",
    )

    records = render_portfolio_input(reporting_ccy)
    if records is not None:
        with st.spinner("Resolving identifiers and fetching market data..."):
            try:
                ctx = build_portfolio_context(
                    records,
                    reporting_currency=reporting_ccy,
                    fetcher=fetcher,
                    resolver=resolver,
                    proxy_map=_proxy_map(),
                )
                st.session_state["portfolio_ctx"] = ctx
            except Exception as exc:  # surface, don't crash the app
                st.error(f"Could not analyse the portfolio: {exc}")

    ctx = st.session_state.get("portfolio_ctx")
    if ctx is not None:
        st.divider()
        render_overview(ctx)
        st.divider()
        render_performance_chart(ctx)
        st.divider()
        render_coverage_notice()


def _risk_page(config, fetcher, reporting_ccy) -> None:
    section_title(
        "Risk & Analytics",
        "Drawdown, value-at-risk, benchmark comparison and diversification.",
    )
    ctx = st.session_state.get("portfolio_ctx")
    if ctx is None:
        st.info("Add your holdings on the **Portfolio & Overview** page first.")
        return

    render_risk_dashboard(ctx, config)

    st.divider()
    st.subheader("Benchmark comparison")
    default_bench = config.get("benchmark", {}).get("default_ticker", "URTH")
    bench_ticker = st.text_input(
        "Benchmark ticker", value=st.session_state.get("bench_ticker", default_bench),
        help="Any Yahoo Finance ticker (e.g. URTH for MSCI World, SPY for S&P 500).",
    ).strip()
    st.session_state["bench_ticker"] = bench_ticker

    if bench_ticker and not looks_like_ticker(bench_ticker):
        st.warning(f"'{bench_ticker}' doesn't look like a valid ticker.")
    elif bench_ticker:
        try:
            with st.spinner("Fetching benchmark..."):
                series, note = build_benchmark_series(
                    bench_ticker, reporting_currency=reporting_ccy, fetcher=fetcher)
        except Exception as exc:
            series, note = None, f"Could not fetch benchmark '{bench_ticker}': {exc}"
        if note:
            st.caption(note)
        render_ratios_panel(ctx, series, bench_ticker.upper(), config)

    st.divider()
    render_correlation_matrix(ctx)
    st.divider()
    render_coverage_notice()


def _frontier_page(config, fetcher, reporting_ccy) -> None:
    section_title(
        "Efficient Frontier",
        "Mean-variance frontier using CAPM-implied (backward-looking) expected returns.",
    )
    ctx = st.session_state.get("portfolio_ctx")
    if ctx is None:
        st.info("Add your holdings on the **Portfolio & Overview** page first.")
        return

    default_bench = config.get("benchmark", {}).get("default_ticker", "URTH")
    bench_ticker = st.text_input(
        "Benchmark / market-proxy ticker", value=st.session_state.get("bench_ticker", default_bench),
        help="Used as the CAPM market portfolio and to estimate each holding's beta.",
    ).strip()
    st.session_state["bench_ticker"] = bench_ticker

    series, label = None, bench_ticker.upper()
    if bench_ticker and not looks_like_ticker(bench_ticker):
        st.warning(f"'{bench_ticker}' doesn't look like a valid ticker; using an "
                   "equal-weighted market proxy instead.")
    elif bench_ticker:
        try:
            with st.spinner("Fetching benchmark..."):
                series, note = build_benchmark_series(
                    bench_ticker, reporting_currency=reporting_ccy, fetcher=fetcher)
            if note:
                st.caption(note)
        except Exception as exc:
            st.caption(f"Could not fetch benchmark '{bench_ticker}': {exc}")

    # Dynamically fetched risk-free rate (^IRX), with a conservative fallback.
    rf_ticker = config.get("benchmark", {}).get("risk_free_ticker", "^IRX")
    try:
        rf = fetcher.fetch_risk_free(rf_ticker)
    except Exception:
        rf = None
    if rf is None:
        rf, rf_source = 0.02, "fallback assumption of 2%"
    else:
        rf_source = rf_ticker

    render_frontier_chart(ctx, series, label, rf, rf_source, config)
    st.divider()
    render_coverage_notice()


def _monte_carlo_page(config, fetcher) -> None:
    section_title(
        "Monte Carlo",
        "Forward projection of portfolio value, with a historical reference.",
    )
    ctx = st.session_state.get("portfolio_ctx")
    if ctx is None:
        st.info("Add your holdings on the **Portfolio & Overview** page first.")
        return
    render_monte_carlo(ctx, fetcher, config)
    st.divider()
    render_coverage_notice()


def _workbench_page(config, fetcher, resolver, reporting_ccy) -> None:
    section_title(
        "Workbench",
        "Test changes to your portfolio: adjust weights, add or remove positions.",
    )
    ctx = st.session_state.get("portfolio_ctx")
    if ctx is None:
        st.info("Add your holdings on the **Portfolio & Overview** page first.")
        return
    render_search_panel(fetcher, _universe())
    st.divider()
    render_workbench_panel(ctx, config, fetcher, resolver, _proxy_map(), reporting_ccy)
    st.divider()
    render_coverage_notice()


def _scenarios_page() -> None:
    section_title(
        "Scenarios",
        "Stress your current portfolio against historical or custom shocks.",
    )
    ctx = st.session_state.get("portfolio_ctx")
    if ctx is None:
        st.info("Add your holdings on the **Portfolio & Overview** page first.")
        return
    render_scenario_panel(ctx, _scenarios())
    st.divider()
    render_coverage_notice()


def _report_export_page(config, fetcher, reporting_ccy) -> None:
    section_title(
        "Report & Export",
        "Generate an AI summary, save versions, and export your portfolio.",
    )
    ctx = st.session_state.get("portfolio_ctx")
    if ctx is None:
        st.info("Add your holdings on the **Portfolio & Overview** page first.")
        return
    render_ai_report(ctx, config)
    st.divider()
    render_save_compare(ctx, config)
    st.divider()
    render_export_panel(ctx, config, fetcher=fetcher, reporting_ccy=reporting_ccy)
    st.divider()
    render_coverage_notice()


if __name__ == "__main__":
    main()
