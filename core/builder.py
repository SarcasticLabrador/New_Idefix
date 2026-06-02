"""Orchestration layer: turn raw user holdings into an analysed portfolio.

This is the one place that wires together the otherwise-independent core
pieces (resolver -> fetcher -> classifier -> portfolio). It contains no UI and
no Streamlit code, so it can be unit-tested with a mock fetcher/resolver.

The expensive network work all happens here, exactly once per "Analyse" action;
the UI caches the returned context in session state and never re-runs this on
incidental reruns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from core.classifier import classify, assign_proxy, Classification
from core.portfolio import Portfolio, MarketData


def build_benchmark_series(ticker: str, *, reporting_currency: str, fetcher):
    """Fetch a benchmark's price history and express it in the reporting
    currency, so it is directly comparable to the portfolio's value series.

    Returns ``(series, note)`` where ``note`` is an optional caveat string
    (e.g. when FX conversion was unavailable).
    """
    if not ticker:
        return None, None
    prices = fetcher.fetch_prices([ticker])
    df = prices.get(ticker)
    if df is None or df.empty:
        return None, f"No price data found for benchmark '{ticker}'."

    price = df["close"].astype("float64")
    meta = (fetcher.fetch_metadata([ticker]) or {}).get(ticker, {}) or {}
    native = meta.get("currency") or reporting_currency
    note = None

    if native and native != reporting_currency:
        fx = fetcher.fetch_fx_series(native, reporting_currency)
        if fx is not None and not fx.empty:
            fx_aligned = fx.reindex(price.index.union(fx.index)).ffill().reindex(price.index)
            price = (price * fx_aligned).dropna()
        else:
            note = (f"No FX rate for the benchmark's currency ({native}) to "
                    f"{reporting_currency}; comparison is shown in {native}.")

    price = price.dropna()
    if price.empty:
        return None, f"Benchmark '{ticker}' had no usable data after conversion."
    return price, note


def build_reporting_series(ticker: str, *, reporting_currency: str, fetcher):
    """Fetch any ticker's price history expressed in the reporting currency.

    Same logic as the benchmark fetch; reused for Monte Carlo proxy indices.
    """
    return build_benchmark_series(ticker, reporting_currency=reporting_currency,
                                  fetcher=fetcher)


@dataclass
class PortfolioContext:
    """Everything the UI needs to render the overview and later analytics."""
    portfolio: Portfolio
    market_data: MarketData
    classifications: Dict[str, Classification] = field(default_factory=dict)
    proxies: Dict[str, Optional[str]] = field(default_factory=dict)
    resolutions: Dict[str, object] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)


def build_portfolio_context(
    records: List[dict],
    *,
    reporting_currency: str,
    fetcher,
    resolver,
    proxy_map: dict,
) -> PortfolioContext:
    """Build a fully-enriched :class:`PortfolioContext` from raw records.

    Each record is ``{'identifier': str, 'units'|'value': float}``.
    """
    diagnostics: List[str] = []

    # Fresh failure list for this build (the fetcher resource is long-lived).
    if hasattr(fetcher, "failed_tickers"):
        fetcher.failed_tickers = []

    # 1) Resolve identifiers (ISIN -> ticker; tickers pass through).
    identifiers = [r["identifier"] for r in records]
    resolutions = resolver.resolve_many(identifiers)

    built_records: List[dict] = []
    for r in records:
        res = resolutions.get(r["identifier"])
        if res is None or not getattr(res, "resolved_ticker", None):
            err = getattr(res, "error", "could not be resolved") if res else "could not be resolved"
            diagnostics.append(f"'{r['identifier']}' was skipped: {err}")
            continue
        built_records.append({**r, "ticker": res.resolved_ticker})

    portfolio = Portfolio.from_records(built_records, reporting_currency)
    tickers = portfolio.required_tickers()

    # 2) Fetch prices and metadata (batched + cached inside the fetcher).
    price_history = fetcher.fetch_prices(tickers)
    metadata = fetcher.fetch_metadata(tickers)

    # 3) Classify and enrich.
    classifications: Dict[str, Classification] = {}
    for t in tickers:
        classifications[t] = classify(metadata.get(t) or {"_ticker": t})
    portfolio.enrich(classifications)

    # 4) Proxy assignment (used later by Monte Carlo; computed now for free).
    proxies = {t: assign_proxy(c, proxy_map) for t, c in classifications.items()}

    # 5) FX series for every native currency that differs from reporting.
    fx_latest: Dict[str, float] = {}
    fx_history: Dict[str, pd.Series] = {}
    for ccy in portfolio.required_fx_currencies():
        series = fetcher.fetch_fx_series(ccy, reporting_currency)
        if series is not None and not series.empty:
            fx_history[ccy] = series
            fx_latest[ccy] = float(series.dropna().iloc[-1])
        else:
            diagnostics.append(
                f"No FX rate found for {ccy} to {reporting_currency}; "
                f"holdings in {ccy} may be undervalued."
            )

    # 6) Latest prices are simply the last close of each fetched series.
    latest_prices: Dict[str, float] = {}
    for t, df in price_history.items():
        if df is not None and not df.empty:
            latest_prices[t] = float(df["close"].dropna().iloc[-1])

    market_data = MarketData(
        reporting_currency=reporting_currency,
        latest_prices=latest_prices,
        price_history=price_history,
        fx_latest=fx_latest,
        fx_history=fx_history,
    )

    # 7) Diagnostics: price-fetch failures and low-confidence classifications.
    for t in getattr(fetcher, "failed_tickers", []):
        diagnostics.append(
            f"No price data for '{t}'. Holdings entered as units cannot be "
            f"valued; holdings entered as a value are still counted."
        )
    low_conf = [t for t, c in classifications.items()
                if c.needs_review or c.asset_class == "other"]
    if low_conf:
        diagnostics.append(
            "Asset-class detection was uncertain for: "
            + ", ".join(low_conf)
            + ". You may want to verify these."
        )

    return PortfolioContext(
        portfolio=portfolio,
        market_data=market_data,
        classifications=classifications,
        proxies=proxies,
        resolutions=resolutions,
        diagnostics=diagnostics,
    )
