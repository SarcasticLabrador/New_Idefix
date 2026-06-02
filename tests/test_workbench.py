"""Tests for the Phase 6 workbench logic (pure, no network).

Run: python -m tests.test_workbench   (or pytest -q)
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from workbench import rebalancer
from workbench import search as sx
from workbench.comparator import summarize_portfolio, METRIC_SPECS
from core.portfolio import Portfolio, MarketData
from core.classifier import Classification


# ------------------------------------------------------------------ rebalancer
def test_target_weights_pro_rata():
    # Leave existing (60/40) and add a new 20 -> existing reduced proportionally.
    tw = rebalancer.target_weights({"A": 60, "B": 40, "C": 20})
    assert abs(sum(tw.values()) - 1.0) < 1e-9
    assert abs(tw["A"] / tw["B"] - 1.5) < 1e-9          # 60:40 ratio preserved
    assert abs(tw["C"] - 1 / 6) < 1e-6                  # 20 / 120

    # Zero / missing weights are dropped.
    tw2 = rebalancer.target_weights({"A": 50, "B": 50, "C": 0})
    assert set(tw2) == {"A", "B"} and abs(tw2["A"] - 0.5) < 1e-9
    assert rebalancer.target_weights({"A": 0}) == {}


# ---------------------------------------------------------------------- search
def test_universe_filters():
    uni = sx.load_universe("data/universe.csv")
    assert not uni.empty and {"ticker", "asset_class", "country", "gics_sector"} <= set(uni.columns)

    fi = sx.filter_categorical(uni, asset_classes=["fixed_income"])
    assert (fi["asset_class"] == "fixed_income").all() and len(fi) > 0

    energy = sx.filter_categorical(uni, sectors=["Energy"])
    assert (energy["gics_sector"] == "Energy").all() and len(energy) > 0

    swiss = sx.filter_categorical(uni, countries=["Switzerland"])
    assert (swiss["country"] == "Switzerland").all() and len(swiss) > 0


def test_ratio_filter():
    df = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "name": ["a", "b", "c"],
                       "asset_class": ["equity"] * 3, "country": ["US"] * 3,
                       "gics_sector": [""] * 3})
    meta = {
        "AAA": {"trailingPE": 30.0, "priceToBook": 12.0},
        "BBB": {"trailingPE": 18.0, "priceToBook": 3.0},
        "CCC": {"trailingPE": None, "priceToBook": 2.0},   # missing P/E
    }
    out = sx.filter_ratios(df, meta, pe_max=20.0)
    assert list(out["ticker"]) == ["BBB"]                  # AAA too high, CCC missing P/E
    out2 = sx.filter_ratios(df, meta, pb_max=5.0)
    assert set(out2["ticker"]) == {"BBB", "CCC"}


# ------------------------------------------------------------------- comparator
def _mock_ctx():
    idx = pd.date_range("2021-01-01", periods=400, freq="D")
    rng = np.random.default_rng(5)

    def walk(s, mu, sig):
        return pd.Series(s * np.exp(np.cumsum(rng.normal(mu, sig, len(idx)))), index=idx)

    pf = Portfolio.from_records([
        {"identifier": "AAA", "ticker": "AAA", "units": 10},
        {"identifier": "BBB", "ticker": "BBB", "units": 20},
    ], reporting_currency="CHF")
    pf.enrich({
        "AAA": Classification(ticker="AAA", asset_class="equity", native_currency="CHF"),
        "BBB": Classification(ticker="BBB", asset_class="fixed_income", native_currency="CHF"),
    })
    md = MarketData(
        reporting_currency="CHF",
        latest_prices={"AAA": 1.0, "BBB": 1.0},
        price_history={"AAA": walk(100, 0.0003, 0.012).to_frame("close"),
                       "BBB": walk(50, 0.0001, 0.005).to_frame("close")},
    )
    return SimpleNamespace(portfolio=pf, market_data=md)


def test_summarize_portfolio():
    ctx = _mock_ctx()
    s = summarize_portfolio(ctx, {"analytics": {"var_confidence": 0.95, "trading_days_per_year": 252}})
    for key, _, _ in METRIC_SPECS:
        assert key in s
    assert s["positions"] == 2
    assert s["total_value"] > 0
    assert abs(sum(s["asset_class"].values()) - 1.0) < 1e-6
    assert s["div_ratio"] is None or s["div_ratio"] >= 1.0 - 1e-6


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
