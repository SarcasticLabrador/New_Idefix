"""Display formatting helpers used across the UI layer.

Pure functions only. None of these touch the network or the cache.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

# Minimal ISO-4217 -> symbol map for the most common reporting currencies.
# Falls back to the code itself when unmapped.
_CURRENCY_SYMBOLS = {
    "CHF": "CHF\u00a0",  # CHF is conventionally written before the amount
    "USD": "$",
    "EUR": "\u20ac",
    "GBP": "\u00a3",
    "JPY": "\u00a5",
    "CAD": "CA$",
    "AUD": "A$",
}


def currency_symbol(code: str) -> str:
    return _CURRENCY_SYMBOLS.get((code or "").upper(), f"{code} ")


def format_money(amount: Optional[float], code: str = "CHF", decimals: int = 0) -> str:
    """Format a monetary amount with thousands separators and a currency symbol."""
    if amount is None:
        return "-"
    sym = currency_symbol(code)
    sign = "-" if amount < 0 else ""
    formatted = f"{abs(amount):,.{decimals}f}"
    # CHF symbol is a prefix-with-space; single-char symbols hug the number.
    if code.upper() == "CHF":
        return f"{sign}{sym}{formatted}"
    return f"{sign}{sym}{formatted}"


def format_percent(value: Optional[float], decimals: int = 1, already_percent: bool = False) -> str:
    """Format a ratio (e.g. 0.123) as a percent string ('12.3%').

    Set already_percent=True if the input is already on a 0-100 scale.
    """
    if value is None:
        return "-"
    pct = value if already_percent else value * 100.0
    return f"{pct:,.{decimals}f}%"


def format_number(value: Optional[float], decimals: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:,.{decimals}f}"


ASSET_CLASS_LABELS = {
    "equity": "Equity",
    "fixed_income": "Fixed Income",
    "real_estate": "Real Estate",
    "commodity": "Commodity",
    "alternative": "Alternative",
    "cash": "Cash",
    "other": "Other",
}


def pretty_asset_class(key: Optional[str]) -> str:
    key = key or "other"
    return ASSET_CLASS_LABELS.get(key, key.replace("_", " ").title())


def format_date(value, fmt: str = "%d %b %Y") -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        return value.strftime(fmt)
    # pandas Timestamp / date-like
    try:
        return value.strftime(fmt)
    except AttributeError:
        return str(value)
