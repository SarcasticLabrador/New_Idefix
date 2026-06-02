"""Portfolio entry form.

Users enter one row per holding: an identifier (ISIN preferred, or ticker) and
EXACTLY ONE of units or value. Validation mirrors core.utils.validation so the
same rules apply here and in the model. Returns clean records on submit, or
None if nothing valid was submitted.
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd
import streamlit as st

from utils.validation import classify_identifier, validate_holding_quantity


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"Identifier": ["", "", ""], "Units": [None, None, None], "Value": [None, None, None]}
    )


def render_portfolio_input(reporting_currency: str) -> Optional[List[dict]]:
    st.subheader("Your holdings")
    st.write(
        "Enter each position on its own row. Use an **ISIN** (preferred) or a "
        "**ticker**, then give *either* the number of units *or* the market "
        f"value in {reporting_currency} \u2014 not both."
    )

    with st.expander("Need examples?"):
        st.markdown(
            "- `US0378331005` or `AAPL` \u2014 Apple\n"
            "- `CH0012032048` or `ROG.SW` \u2014 Roche\n"
            "- `URTH` \u2014 iShares MSCI World ETF\n"
            "- `IE00B4L5Y983` \u2014 iShares Core MSCI World (UCITS)\n\n"
            "Put a number under **Units** *or* under **Value**, leaving the other blank."
        )

    if "holdings_df" not in st.session_state:
        st.session_state["holdings_df"] = _empty_frame()

    edited = st.data_editor(
        st.session_state["holdings_df"],
        num_rows="dynamic",
        width='stretch',
        hide_index=True,
        key="holdings_editor",
        column_config={
            "Identifier": st.column_config.TextColumn(
                "Identifier", help="ISIN (preferred) or ticker symbol.", width="medium"
            ),
            "Units": st.column_config.NumberColumn(
                "Units", help="Number of shares/units held. Leave blank if entering a value.",
                min_value=0.0, step=1.0, format="%.4f",
            ),
            "Value": st.column_config.NumberColumn(
                f"Value ({reporting_currency})",
                help=f"Market value in {reporting_currency}. Leave blank if entering units.",
                min_value=0.0, step=100.0, format="%.2f",
            ),
        },
    )

    analyse = st.button("Analyse portfolio", type="primary")
    if not analyse:
        return None

    records, errors = _validate_rows(edited)
    if errors:
        st.error("Please fix the following before analysing:\n\n- " + "\n- ".join(errors))
        return None
    if not records:
        st.warning("Add at least one holding with an identifier and a units or value figure.")
        return None

    # Persist what the user typed so it survives reruns.
    st.session_state["holdings_df"] = edited.reset_index(drop=True)
    return records


def _validate_rows(edited: pd.DataFrame):
    records: List[dict] = []
    errors: List[str] = []

    for i, row in edited.iterrows():
        ident = str(row.get("Identifier") or "").strip()
        if not ident:
            continue  # blank rows are simply ignored

        units = row.get("Units")
        value = row.get("Value")
        units = None if (units is None or pd.isna(units)) else float(units)
        value = None if (value is None or pd.isna(value)) else float(value)

        if classify_identifier(ident) == "unknown":
            errors.append(f"Row {i + 1}: '{ident}' is not a valid ISIN or ticker.")
            continue
        try:
            validate_holding_quantity(units, value)
        except ValueError as exc:
            errors.append(f"Row {i + 1} ({ident}): {exc}")
            continue

        rec = {"identifier": ident}
        if units is not None:
            rec["units"] = units
        else:
            rec["value"] = value
        records.append(rec)

    return records, errors
