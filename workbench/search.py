"""Search/filter over the curated universe (data/universe.csv).

Categorical filtering (asset class, country, GICS sector) is pure and offline.
Financial-ratio filtering uses Yahoo metadata that the caller fetches for the
categorical matches (ratios are an equities-mostly, live-data concern, so we
only fetch them for the reduced candidate set).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def load_universe(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path).fillna("")
    for col in ("asset_class", "country", "gics_sector"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def distinct_values(df: pd.DataFrame, column: str) -> List[str]:
    if column not in df.columns:
        return []
    vals = [v for v in df[column].unique() if str(v).strip()]
    return sorted(vals)


def filter_categorical(df: pd.DataFrame, asset_classes: Optional[List[str]] = None,
                       countries: Optional[List[str]] = None,
                       sectors: Optional[List[str]] = None) -> pd.DataFrame:
    out = df
    if asset_classes:
        out = out[out["asset_class"].isin(asset_classes)]
    if countries:
        out = out[out["country"].isin(countries)]
    if sectors:
        out = out[out["gics_sector"].isin(sectors)]
    return out.reset_index(drop=True)


def filter_ratios(df: pd.DataFrame, metadata: Dict[str, dict],
                  pe_max: Optional[float] = None,
                  pb_max: Optional[float] = None) -> pd.DataFrame:
    """Attach P/E, P/B, dividend yield from metadata and apply max thresholds.

    Rows whose ratio is missing are excluded when a threshold for that ratio is
    set (ratio coverage is incomplete, especially for funds and non-US names).
    """
    rows = []
    for _, row in df.iterrows():
        md = metadata.get(row["ticker"], {}) or {}
        pe = md.get("trailingPE")
        pb = md.get("priceToBook")
        dy = md.get("dividendYield")

        if pe_max is not None and not (isinstance(pe, (int, float)) and pe <= pe_max):
            continue
        if pb_max is not None and not (isinstance(pb, (int, float)) and pb <= pb_max):
            continue

        enriched = dict(row)
        enriched["trailingPE"] = pe
        enriched["priceToBook"] = pb
        enriched["dividendYield"] = dy
        rows.append(enriched)

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(df.columns))
