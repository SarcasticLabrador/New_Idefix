"""Unit tests for the Phase 1 core layer (pure logic only - no network).

Run from the project root with either:
    python -m tests.test_core
    pytest -q
"""
from __future__ import annotations

import tempfile

import pandas as pd

from utils.validation import (
    is_isin, looks_like_ticker, classify_identifier,
    validate_holding_quantity, safe_filename,
)
from core.cache_manager import CacheManager
from core import classifier as clf
from core.resolver import SecurityResolver
from core.portfolio import Portfolio, MarketData


# --------------------------------------------------------------- validation
def test_isin_validation():
    assert is_isin("US0378331005")          # Apple - valid check digit
    assert is_isin("CH0012032048")          # Roche - valid check digit
    assert not is_isin("US0378331006")      # wrong check digit
    assert not is_isin("US037833100")       # too short
    assert not is_isin("ZZZZZZZZZZZZ")      # bad check digit
    assert classify_identifier("US0378331005") == "isin"
    assert classify_identifier("AAPL") == "ticker"
    assert classify_identifier("ROG.SW") == "ticker"
    assert classify_identifier("@@@") == "unknown"
    assert looks_like_ticker("^IRX")
    assert looks_like_ticker("EURCHF=X")


def test_holding_quantity_rules():
    validate_holding_quantity(10, None)     # ok: units only
    validate_holding_quantity(None, 5000)   # ok: value only
    for bad in [(10, 5000), (None, None), (-1, None), (None, 0)]:
        try:
            validate_holding_quantity(*bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass


def test_safe_filename():
    assert safe_filename("^IRX") == "_CARET_IRX"
    assert safe_filename("EURCHF=X") == "EURCHF_EQ_X"
    assert safe_filename("BRK.B") == "BRK.B"


# --------------------------------------------------------------------- cache
def test_cache_roundtrip_and_staleness():
    with tempfile.TemporaryDirectory() as tmp:
        fresh = CacheManager(tmp, price_ttl_hours=24, metadata_ttl_days=7,
                             resolution_ttl_days=30)
        df = pd.DataFrame({"close": [1.0, 2.0, 3.0]},
                          index=pd.date_range("2024-01-01", periods=3))
        fresh.set_prices("AAPL", df)
        got = fresh.get_prices("AAPL")
        assert got is not None and len(got) == 3

        fresh.set_metadata("AAPL", {"quoteType": "EQUITY", "_ticker": "AAPL"})
        assert fresh.get_metadata("AAPL")["quoteType"] == "EQUITY"

        # A zero TTL means nothing is ever fresh.
        stale = CacheManager(tmp, price_ttl_hours=0, metadata_ttl_days=0,
                             resolution_ttl_days=0)
        assert stale.get_prices("AAPL") is None
        assert stale.get_metadata("AAPL") is None


# ---------------------------------------------------------------- classifier
def test_classifier_equity_and_funds():
    eq = clf.classify({"_ticker": "AAPL", "quoteType": "EQUITY",
                       "longName": "Apple Inc.", "sector": "Technology",
                       "currency": "USD", "country": "United States"})
    assert eq.asset_class == "equity"
    assert eq.wrapper_type == "Single Stock"
    assert eq.confidence == "high"

    bond = clf.classify({"_ticker": "AGG", "quoteType": "ETF",
                        "longName": "iShares Core US Aggregate Bond ETF",
                        "category": "Intermediate Core Bond", "currency": "USD"})
    assert bond.asset_class == "fixed_income"
    assert bond.wrapper_type == "ETF"

    gold = clf.classify({"_ticker": "GLD", "quoteType": "ETF",
                        "longName": "SPDR Gold Shares", "category": "Commodities Focused"})
    assert gold.asset_class == "commodity"

    unknown = clf.classify({"_ticker": "ZZZ", "quoteType": "ETF",
                           "longName": "Mystery Fund"})
    assert unknown.asset_class == "other"
    assert unknown.needs_review


def test_proxy_assignment():
    proxy_map = clf.load_proxy_map("data/proxy_map.yaml")
    eq_us = clf.Classification(ticker="X", asset_class="equity", region="us_large_cap")
    assert clf.assign_proxy(eq_us, proxy_map) == "SPY"
    bond = clf.Classification(ticker="Y", asset_class="fixed_income", region=None)
    assert clf.assign_proxy(bond, proxy_map) == "AGG"
    weird = clf.Classification(ticker="Z", asset_class="nonsense", region=None)
    assert clf.assign_proxy(weird, proxy_map) == "URTH"   # top-level default


# ------------------------------------------------------------------ resolver
def test_resolver_passthrough_and_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        cache = CacheManager(tmp, 24, 7, 30)
        r = SecurityResolver(cache)
        res = r.resolve_many(["AAPL", "@@@bad"])
        assert res["AAPL"].id_type == "ticker"
        assert res["AAPL"].resolved_ticker == "AAPL"
        assert res["@@@bad"].id_type == "unknown"


def test_resolver_openfigi_parse():
    # Exercises the exchange-suffix mapping without any network call.
    job = {"data": [{"ticker": "ROG", "exchCode": "SW", "name": "Roche Holding"}]}
    rec = SecurityResolver._parse_job("CH0012032048", job)
    assert rec.resolved_ticker == "ROG.SW"
    assert "ROG.SW" in rec.candidates and "ROG" in rec.candidates
    assert rec.name == "Roche Holding"


# ------------------------------------------------------------------ portfolio
def _mock_market_data():
    idx = pd.date_range("2020-01-01", periods=6, freq="YE")
    md = MarketData(reporting_currency="CHF")
    # AAA trades in USD, full history.
    md.latest_prices["AAA"] = 100.0
    md.price_history["AAA"] = pd.DataFrame(
        {"close": [60, 70, 80, 90, 95, 100]}, index=idx)
    # BBB trades in CHF, shorter history (starts later).
    md.latest_prices["BBB"] = 50.0
    md.price_history["BBB"] = pd.DataFrame(
        {"close": [40, 45, 50]}, index=idx[-3:])
    # FX USD->CHF, roughly 0.9, with a small history.
    md.fx_latest["USD"] = 0.9
    md.fx_history["USD"] = pd.Series([0.95, 0.94, 0.93, 0.92, 0.91, 0.9], index=idx)
    return md


def test_portfolio_valuation_and_breakdowns():
    md = _mock_market_data()
    pf = Portfolio.from_records([
        {"identifier": "AAA", "ticker": "AAA", "units": 10},      # units, USD
        {"identifier": "BBB", "ticker": "BBB", "value": 5000},    # value, CHF
    ], reporting_currency="CHF")
    pf.enrich({
        "AAA": clf.Classification(ticker="AAA", asset_class="equity",
                                  native_currency="USD", name="Alpha"),
        "BBB": clf.Classification(ticker="BBB", asset_class="fixed_income",
                                  native_currency="CHF", name="Beta"),
    })

    # AAA value = 10 units * 100 USD * 0.9 = 900 CHF; BBB value = 5000 CHF.
    values = pf.current_values(md)
    assert abs(values[0] - 900.0) < 1e-6
    assert abs(values[1] - 5000.0) < 1e-6
    assert abs(pf.total_value(md) - 5900.0) < 1e-6

    w = pf.weights(md)
    assert abs(w[0] - 900 / 5900) < 1e-6

    # Implied units for BBB = 5000 / (50 * 1.0) = 100.
    assert abs(pf.implied_units(pf.holdings[1], md) - 100.0) < 1e-6

    ccy = pf.currency_breakdown(md)
    assert abs(ccy["USD"] - 900.0) < 1e-6 and abs(ccy["CHF"] - 5000.0) < 1e-6

    ac = pf.asset_class_breakdown(md)
    assert abs(ac["equity"] - 900.0) < 1e-6
    assert abs(ac["fixed_income"] - 5000.0) < 1e-6

    fx_currencies = pf.required_fx_currencies()
    assert fx_currencies == ["USD"]


def test_portfolio_history_reconstruction():
    md = _mock_market_data()
    pf = Portfolio.from_records([
        {"identifier": "AAA", "ticker": "AAA", "units": 10},
        {"identifier": "BBB", "ticker": "BBB", "value": 5000},
    ], reporting_currency="CHF")
    pf.enrich({
        "AAA": clf.Classification(ticker="AAA", asset_class="equity",
                                  native_currency="USD", name="Alpha"),
        "BBB": clf.Classification(ticker="BBB", asset_class="fixed_income",
                                  native_currency="CHF", name="Beta"),
    })
    series = pf.historical_value_series(md)
    # History starts at BBB's inception (latest common date) -> 3 points.
    assert len(series) == 3
    # Final point should equal the current total value (5900 CHF).
    assert abs(series.iloc[-1] - 5900.0) < 1e-6
    assert series.is_monotonic_increasing  # both legs rise over the window


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
