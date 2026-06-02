"""Tests for core.builder using mock fetcher/resolver (no network).

Run: python -m tests.test_builder   (or pytest -q)
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from core.builder import build_portfolio_context
from core.classifier import load_proxy_map


class MockFetcher:
    def __init__(self, prices, metadata, fx):
        self._prices = prices
        self._metadata = metadata
        self._fx = fx
        self.failed_tickers = []

    def fetch_prices(self, tickers):
        out = {}
        for t in tickers:
            if t in self._prices:
                out[t] = self._prices[t]
            else:
                self.failed_tickers.append(t)
        return out

    def fetch_metadata(self, tickers):
        return {t: self._metadata.get(t, {"_ticker": t}) for t in tickers}

    def fetch_fx_series(self, frm, to):
        return self._fx.get((frm, to), pd.Series(dtype="float64"))


class MockResolver:
    def __init__(self, mapping):
        self._m = mapping

    def resolve_many(self, idents):
        return {
            i: SimpleNamespace(resolved_ticker=self._m.get(i, i), error=None)
            for i in idents
        }


def _fixtures():
    idx = pd.date_range("2020-01-01", periods=6, freq="YE")
    prices = {
        "AAA": pd.DataFrame({"close": [60, 70, 80, 90, 95, 100]}, index=idx),
        "BBB": pd.DataFrame({"close": [40, 45, 50]}, index=idx[-3:]),
    }
    metadata = {
        "AAA": {"_ticker": "AAA", "quoteType": "EQUITY", "longName": "Alpha Corp",
                "currency": "USD", "country": "United States", "sector": "Technology"},
        "BBB": {"_ticker": "BBB", "quoteType": "ETF", "longName": "Beta Bond ETF",
                "category": "Intermediate Core Bond", "currency": "CHF"},
    }
    fx = {("USD", "CHF"): pd.Series([0.95, 0.94, 0.93, 0.92, 0.91, 0.9], index=idx)}
    return prices, metadata, fx


def test_build_context_end_to_end():
    prices, metadata, fx = _fixtures()
    fetcher = MockFetcher(prices, metadata, fx)
    resolver = MockResolver({"AAA": "AAA", "BBB": "BBB"})
    proxy_map = load_proxy_map("data/proxy_map.yaml")

    records = [
        {"identifier": "AAA", "units": 10},     # USD, units
        {"identifier": "BBB", "value": 5000},   # CHF, value
    ]
    ctx = build_portfolio_context(
        records, reporting_currency="CHF",
        fetcher=fetcher, resolver=resolver, proxy_map=proxy_map,
    )

    pf, md = ctx.portfolio, ctx.market_data

    # Classification flowed through.
    assert pf.holdings[0].asset_class == "equity"
    assert pf.holdings[1].asset_class == "fixed_income"
    assert pf.holdings[0].native_currency == "USD"

    # Valuation: 10 * 100 USD * 0.9 = 900 CHF, plus 5000 CHF = 5900.
    assert abs(pf.total_value(md) - 5900.0) < 1e-6

    # Latest prices derived from history.
    assert md.latest_prices["AAA"] == 100.0 and md.latest_prices["BBB"] == 50.0

    # Proxies assigned for every ticker.
    assert all(ctx.proxies[t] for t in pf.required_tickers())

    # Clean inputs -> no diagnostics.
    assert ctx.diagnostics == []

    # History reconstructs and ends at the current total.
    series = pf.historical_value_series(md)
    assert not series.empty
    assert abs(series.iloc[-1] - 5900.0) < 1e-6


def test_build_context_flags_failures():
    prices, metadata, fx = _fixtures()
    del prices["BBB"]                       # simulate a missing price series
    fetcher = MockFetcher(prices, metadata, fx)
    resolver = MockResolver({"AAA": "AAA", "BBB": "BBB"})
    proxy_map = load_proxy_map("data/proxy_map.yaml")

    records = [
        {"identifier": "AAA", "units": 10},
        {"identifier": "BBB", "value": 5000},   # value still counts despite no price
    ]
    ctx = build_portfolio_context(
        records, reporting_currency="CHF",
        fetcher=fetcher, resolver=resolver, proxy_map=proxy_map,
    )
    # BBB has no price, but its entered value (5000) still counts; AAA = 900.
    assert abs(ctx.portfolio.total_value(ctx.market_data) - 5900.0) < 1e-6
    assert any("BBB" in d for d in ctx.diagnostics)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
