"""Shared layout: page configuration, the sidebar, navigation, and the
persistent data-coverage notice that we agreed to surface to users.
"""
from __future__ import annotations

import streamlit as st

# Sections in build order. Only those marked ready are selectable today.
_SECTIONS = [
    ("Portfolio & Overview", True),
    ("Risk & Analytics", True),
    ("Efficient Frontier", True),
    ("Monte Carlo", True),
    ("Workbench", True),
    ("Scenarios", True),
    ("Report & Export", True),
]


def setup_page() -> None:
    st.set_page_config(
        page_title="Portfolio Analytics",
        page_icon="\U0001F4C8",  # chart-increasing
        layout="wide",
        initial_sidebar_state="expanded",
    )


def render_sidebar(config: dict) -> str:
    """Render the sidebar and return the selected section name."""
    with st.sidebar:
        st.title("Portfolio Analytics")
        st.caption("Analyse and forward-simulate an investment portfolio.")

        ready = [name for name, ok in _SECTIONS if ok]
        upcoming = [name for name, ok in _SECTIONS if not ok]
        selection = st.radio("Section", ready, index=0)

        if upcoming:
            st.caption("Coming in later phases: " + ", ".join(upcoming) + ".")

        st.divider()
        reporting_ccy = config.get("reporting", {}).get("currency", "CHF")
        benchmark = config.get("benchmark", {}).get("default_ticker", "URTH")
        st.markdown(f"**Reporting currency:** {reporting_ccy}")
        st.markdown(f"**Default benchmark:** {benchmark}")

        st.divider()
        if st.button("Clear cached market data", width='stretch'):
            st.session_state["_clear_cache"] = True

    return selection


def render_coverage_notice() -> None:
    """The agreed, non-intrusive caveat about Yahoo Finance metadata coverage."""
    st.caption(
        "Sector and ratio data come from Yahoo Finance. Coverage is most "
        "complete for exchange-listed equities; ETF, bond and non-US security "
        "metadata may be partial. Values entered directly are treated as being "
        "in the reporting currency."
    )


def section_title(title: str, subtitle: str | None = None) -> None:
    st.header(title)
    if subtitle:
        st.caption(subtitle)
