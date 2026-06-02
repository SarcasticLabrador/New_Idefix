"""Search and filter for new investments over the curated universe."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from workbench import search as sx
from utils.formatting import pretty_asset_class, format_number, format_percent


def render_search_panel(fetcher, universe: pd.DataFrame) -> None:
    st.subheader("Find new investments")
    st.caption("Filter the bundled universe of common ETFs and large caps. "
               "Ratio filters fetch live data for the matches (equities-mostly).")

    with st.form("search_form"):
        c1, c2, c3 = st.columns(3)
        asset_classes = c1.multiselect(
            "Asset class", sx.distinct_values(universe, "asset_class"),
            format_func=pretty_asset_class)
        countries = c2.multiselect("Country / region", sx.distinct_values(universe, "country"))
        sectors = c3.multiselect("GICS sector", sx.distinct_values(universe, "gics_sector"))

        c4, c5 = st.columns(2)
        pe_max = c4.number_input("Max P/E (0 = off)", min_value=0.0, value=0.0, step=1.0)
        pb_max = c5.number_input("Max P/B (0 = off)", min_value=0.0, value=0.0, step=0.5)
        submitted = st.form_submit_button("Search", type="primary")

    if submitted:
        matches = sx.filter_categorical(universe, asset_classes or None,
                                        countries or None, sectors or None)
        pe = pe_max if pe_max > 0 else None
        pb = pb_max if pb_max > 0 else None
        if (pe or pb) and not matches.empty:
            with st.spinner("Fetching ratios for matches..."):
                meta = fetcher.fetch_metadata(list(matches["ticker"]))
            matches = sx.filter_ratios(matches, meta, pe_max=pe, pb_max=pb)
        st.session_state["wb_search_results"] = matches

    results = st.session_state.get("wb_search_results")
    if results is None:
        return
    if results.empty:
        st.info("No matches. Try loosening the filters.")
        return

    display = results.copy()
    display["asset_class"] = display["asset_class"].map(pretty_asset_class)
    rename = {"ticker": "Ticker", "name": "Name", "asset_class": "Asset class",
              "country": "Country", "gics_sector": "GICS sector"}
    cols = ["ticker", "name", "asset_class", "country", "gics_sector"]
    if "trailingPE" in display.columns:
        display["trailingPE"] = display["trailingPE"].map(lambda v: format_number(v) if pd.notna(v) else "-")
        display["priceToBook"] = display["priceToBook"].map(lambda v: format_number(v) if pd.notna(v) else "-")
        rename.update({"trailingPE": "P/E", "priceToBook": "P/B"})
        cols += ["trailingPE", "priceToBook"]
    st.dataframe(display[cols].rename(columns=rename), width="stretch", hide_index=True)

    picks = st.multiselect("Add to workbench", list(results["ticker"]))
    if st.button("Add selected", disabled=not picks):
        existing = set(st.session_state.get("wb_new_tickers", []))
        existing.update(picks)
        st.session_state["wb_new_tickers"] = sorted(existing)
        st.toast(f"Added {len(picks)} ticker(s) to the workbench.")
