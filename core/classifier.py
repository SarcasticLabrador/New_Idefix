"""Classify each holding by wrapper type and underlying asset class, and assign
a Monte Carlo proxy index when needed.

Yahoo Finance metadata is inconsistent, so classification is heuristic and is
strongest for exchange-listed equities. Every result carries a ``confidence``
flag so the UI can surface the coverage caveat we agreed to display.

The keyword tables below are intentionally module-level constants so they are
easy to edit. They could later be externalised to a YAML file without changing
any calling code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# --------------------------------------------------------------- vocabularies
# quoteType (from Yahoo) -> human-readable wrapper type.
_WRAPPER_BY_QUOTETYPE = {
    "EQUITY": "Single Stock",
    "ETF": "ETF",
    "MUTUALFUND": "Mutual Fund",
    "INDEX": "Index",
    "CURRENCY": "Currency",
    "CRYPTOCURRENCY": "Crypto",
    "FUTURE": "Future",
}

# Asset class implied directly by quoteType, where unambiguous.
_ASSET_CLASS_BY_QUOTETYPE = {
    "EQUITY": "equity",
    "CRYPTOCURRENCY": "alternative",
    "CURRENCY": "cash",
}

# Keyword -> asset_class, scanned against category + name + sector text for funds.
# Order matters: earlier entries win.
_ASSET_CLASS_KEYWORDS: List[tuple] = [
    ("real_estate", ("real estate", "reit", "property")),
    ("fixed_income", ("bond", "treasury", "gilt", "fixed income", "aggregate",
                       "credit", "corporate debt", "high yield", "sovereign",
                       "muni", "tips", "duration")),
    ("commodity", ("gold", "silver", "commodity", "commodities", "oil", "energy",
                   "metals", "natural gas", "agriculture", "platinum")),
    ("alternative", ("hedge", "alternative", "managed futures", "absolute return",
                     "long/short", "market neutral", "private equity", "crypto")),
    ("cash", ("money market", "ultra short", "cash", "t-bill", "treasury bill")),
    ("equity", ("equity", "stock", "shares", "dividend", "growth", "value",
                "large cap", "small cap", "mid cap", "index", "s&p", "500",
                "world", "emerging", "sector", "msci", "ftse", "nasdaq")),
]

# Region inference -------------------------------------------------------------
_EUROPE_COUNTRIES = {
    "switzerland", "germany", "france", "united kingdom", "uk", "netherlands",
    "spain", "italy", "sweden", "denmark", "norway", "finland", "belgium",
    "austria", "portugal", "ireland", "luxembourg",
}
_REGION_KEYWORDS: List[tuple] = [
    ("emerging_markets", ("emerging", " em ", "frontier")),
    ("global", ("world", "global", "all country", "acwi")),
    ("japan", ("japan",)),
    ("asia_pacific", ("asia", "pacific", "china", "india")),
    ("europe", ("europe", "euro ", "eurozone", "stoxx")),
    ("us_small_cap", ("small cap", "russell 2000", "small-cap")),
    ("us_large_cap", ("s&p 500", "large cap", "500")),
    ("us", ("u.s.", "us ", "united states", "nasdaq", "dow")),
]


@dataclass
class Classification:
    ticker: str
    wrapper_type: str = "Other"
    asset_class: str = "other"      # equity|fixed_income|real_estate|commodity|alternative|cash|other
    region: Optional[str] = None
    sector: Optional[str] = None
    native_currency: Optional[str] = None
    confidence: str = "low"         # 'high' for direct-equity, 'low' for fund inference
    needs_review: bool = False
    name: Optional[str] = None


def classify(metadata: dict) -> Classification:
    """Build a Classification from a Yahoo metadata dict (see fetcher._safe_info)."""
    md = metadata or {}
    ticker = md.get("_ticker", "")
    quote_type = (md.get("quoteType") or "").upper()
    wrapper = _WRAPPER_BY_QUOTETYPE.get(quote_type, "Other")
    name = md.get("longName") or md.get("shortName")
    sector = md.get("sector")
    currency = md.get("currency")

    cls = Classification(
        ticker=ticker, wrapper_type=wrapper, sector=sector,
        native_currency=currency, name=name,
    )

    # 1) Direct mapping for unambiguous quote types.
    if quote_type in _ASSET_CLASS_BY_QUOTETYPE:
        cls.asset_class = _ASSET_CLASS_BY_QUOTETYPE[quote_type]
        cls.confidence = "high" if quote_type == "EQUITY" else "low"
    else:
        # 2) Keyword inference for funds / ETFs / indices.
        haystack = " ".join(
            str(x).lower() for x in (md.get("category"), name, sector) if x
        )
        cls.asset_class = _infer_asset_class(haystack)
        cls.confidence = "low"
        cls.needs_review = cls.asset_class == "other"

    # Region (used mainly for proxy selection).
    cls.region = _infer_region(md, name)
    return cls


def _infer_asset_class(haystack: str) -> str:
    if not haystack.strip():
        return "other"
    for asset_class, words in _ASSET_CLASS_KEYWORDS:
        if any(w in haystack for w in words):
            return asset_class
    return "other"


def _infer_region(md: dict, name: Optional[str]) -> Optional[str]:
    country = (md.get("country") or "").strip().lower()
    if country in {"united states", "usa", "us"}:
        base = "us"
    elif country in _EUROPE_COUNTRIES:
        base = "europe"
    else:
        base = None

    haystack = " ".join(
        str(x).lower() for x in (name, md.get("category"), md.get("region")) if x
    )
    for region, words in _REGION_KEYWORDS:
        if any(w in haystack for w in words):
            return region
    return base


# ----------------------------------------------------------------- proxy map
def load_proxy_map(path: str | Path) -> dict:
    """Load the master proxy index map (data/proxy_map.yaml)."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def assign_proxy(classification: Classification, proxy_map: dict) -> Optional[str]:
    """Pick a proxy ticker for an asset with insufficient history.

    Lookup order: (asset_class, region) -> (asset_class, 'default') ->
    top-level 'default'.
    """
    ac = classification.asset_class
    region = classification.region
    bucket = proxy_map.get(ac)

    if isinstance(bucket, dict):
        if region and region in bucket:
            return bucket[region]
        if "default" in bucket:
            return bucket["default"]
    elif isinstance(bucket, str):
        return bucket

    return proxy_map.get("default")
