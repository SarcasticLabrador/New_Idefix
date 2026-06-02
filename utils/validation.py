"""Input validation helpers.

Pure functions only - no I/O, no network. Imported by core.resolver,
core.portfolio and the UI input layer.
"""
from __future__ import annotations

import re
from typing import Optional

# An ISIN is 2 letters (country) + 9 alphanumeric (NSIN) + 1 check digit.
_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")

# A loose ticker pattern: letters/digits with common suffix punctuation that
# Yahoo Finance uses, e.g. BRK.B, RDSA.AS, ^IRX, EURCHF=X.
_TICKER_RE = re.compile(r"^[\^A-Za-z0-9][A-Za-z0-9.\-=]{0,14}$")


def is_isin(value: str) -> bool:
    """Return True only if *value* is a structurally valid ISIN, including a
    correct check digit. A 12-character string that merely *looks* like an ISIN
    but fails the check digit returns False."""
    if not value:
        return False
    value = value.strip().upper()
    if not _ISIN_RE.match(value):
        return False
    return _isin_check_digit_ok(value)


def _isin_check_digit_ok(isin: str) -> bool:
    """Validate the ISIN check digit using the Luhn (mod-10) algorithm.

    Each letter is converted to two digits (A=10, B=11, ... Z=35) and expanded
    into the digit string before applying Luhn from the rightmost digit.
    """
    # Convert letters to their numeric values, building one long digit string.
    digits = ""
    for ch in isin:
        if ch.isalpha():
            digits += str(ord(ch) - 55)  # 'A' -> 10 ... 'Z' -> 35
        else:
            digits += ch

    total = 0
    # Luhn: starting from the rightmost (check) digit, leave it as-is and
    # double every SECOND digit moving left. So the first reversed digit is
    # not doubled.
    double = False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        double = not double
    return total % 10 == 0


def looks_like_ticker(value: str) -> bool:
    """Loose check that *value* could be a ticker symbol. Deliberately permissive;
    the authoritative test is whether Yahoo Finance returns data for it."""
    if not value:
        return False
    return bool(_TICKER_RE.match(value.strip()))


def classify_identifier(value: str) -> str:
    """Return 'isin', 'ticker', or 'unknown' for a raw user identifier."""
    if value is None:
        return "unknown"
    v = value.strip()
    if is_isin(v):
        return "isin"
    if looks_like_ticker(v):
        return "ticker"
    return "unknown"


def validate_holding_quantity(units: Optional[float], value: Optional[float]) -> None:
    """Enforce the rule that a holding carries EXACTLY ONE of units or value,
    and that the supplied figure is a positive number.

    Raises ValueError with a user-friendly message on any violation.
    """
    has_units = units is not None
    has_value = value is not None

    if has_units and has_value:
        raise ValueError(
            "Enter either a number of units or a market value for this holding, "
            "not both."
        )
    if not has_units and not has_value:
        raise ValueError(
            "Each holding needs either a number of units or a market value."
        )

    qty = units if has_units else value
    try:
        qty = float(qty)
    except (TypeError, ValueError):
        raise ValueError("Quantity must be a number.")
    if qty <= 0:
        raise ValueError("Quantity must be a positive number.")


def safe_filename(ticker: str) -> str:
    """Turn a ticker into a filesystem-safe stem for the cache.

    Yahoo symbols can contain characters illegal or awkward in filenames
    (^IRX, BRK.B, EURCHF=X). We percent-ish encode the unsafe ones reversibly
    enough for our needs (collisions are not a concern within a single cache).
    """
    mapping = {
        "^": "_CARET_",
        "=": "_EQ_",
        "/": "_SLASH_",
        "\\": "_BSLASH_",
        ":": "_COLON_",
        "*": "_STAR_",
        "?": "_Q_",
        '"': "_DQ_",
        "<": "_LT_",
        ">": "_GT_",
        "|": "_PIPE_",
        " ": "_",
    }
    out = ticker
    for bad, good in mapping.items():
        out = out.replace(bad, good)
    return out
