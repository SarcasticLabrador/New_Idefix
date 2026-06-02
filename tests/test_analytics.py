"""Unit tests for the Phase 3 analytics layer (pure, no network).

Run: python -m tests.test_analytics   (or pytest -q)
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from analytics import performance as perf
from analytics import risk
from analytics import ratios
from analytics import diversification as dv
from core.portfolio import Portfolio, MarketData
from core.classifier import Classification


# --------------------------------------------------------------- performance
def test_returns_and_drawdown():
    idx = pd.date_range("2021-01-01", periods=7, freq="D")
    values = pd.Series([100, 110, 121, 100, 90, 121, 130], index=idx, dtype="float64")

    r = perf.to_returns(values)
    assert abs(r.iloc[0] - 0.10) < 1e-9          # 100 -> 110

    dd = perf.max_drawdown(values)
    assert abs(dd["max_drawdown"] - (90 / 121 - 1)) < 1e-9
    assert dd["trough_date"] == idx[4]           # the 90
    assert dd["peak_date"] == idx[2]             # the 121 before the fall
    assert dd["recovered"] and dd["recovery_date"] == idx[5]


def test_annualized_return():
    # 1% per day for 252 days -> (1.01)^252 - 1 annualised back to itself.
    r = pd.Series([0.01] * 252, index=pd.date_range("2021-01-01", periods=252))
    ann = perf.annualized_return(r, 252)
    assert abs(ann - (1.01 ** 252 - 1)) < 1e-6


# --------------------------------------------------------------------- risk
def test_volatility_and_var():
    rng = np.random.default_rng(1)
    arr = rng.normal(0, 0.01, 1000)
    r = pd.Series(arr, index=pd.date_range("2020-01-01", periods=1000))

    expected_vol = float(np.std(arr, ddof=1) * np.sqrt(252))
    assert abs(risk.volatility(r, True, 252) - expected_vol) < 1e-9

    expected_var = -float(np.quantile(arr, 0.05))
    assert abs(risk.historical_var(r, 0.95) - expected_var) < 1e-9

    cvar = risk.conditional_var(r, 0.95)
    assert cvar >= risk.historical_var(r, 0.95)   # ES is at least as large as VaR

    rv = risk.rolling_volatility(r, 252, 252).dropna()
    assert len(rv) == len(arr) - 251


# ------------------------------------------------------------------- ratios
def test_benchmark_ratios():
    idx = pd.date_range("2021-01-01", periods=300)
    active = np.random.default_rng(2).normal(0.0002, 0.003, 300)
    bench = pd.Series(0.0, index=idx)            # flat benchmark
    port = pd.Series(active, index=idx)          # so active returns == port

    ar = ratios.active_return(port, bench, True, 252)
    te = ratios.tracking_error(port, bench, True, 252)
    assert abs(ar - float(np.mean(active) * 252)) < 1e-9
    assert abs(te - float(np.std(active, ddof=1) * np.sqrt(252))) < 1e-9
    assert abs(ratios.information_ratio(port, bench, 252) - ar / te) < 1e-9

    # Beta: portfolio exactly twice the benchmark -> beta 2.
    b = pd.Series(np.random.default_rng(3).normal(0, 0.01, 300), index=idx)
    p = 2.0 * b
    assert abs(ratios.beta(p, b) - 2.0) < 1e-9


# ----------------------------------------------------------- diversification
def test_diversification_ratio():
    idx = pd.date_range("2020-01-01", periods=2000)
    rng = np.random.default_rng(4)
    a = rng.normal(0, 0.01, 2000)

    # Two identical assets -> no diversification benefit (DR == 1).
    same = pd.DataFrame({"X": a, "Y": a}, index=idx)
    dr_same = dv.diversification_ratio(same, {"X": 0.5, "Y": 0.5})
    assert abs(dr_same - 1.0) < 1e-6
    assert abs(dv.average_correlation(same) - 1.0) < 1e-6

    # Two independent assets, equal weight -> DR ~ sqrt(2).
    indep = pd.DataFrame({"X": a, "Y": rng.normal(0, 0.01, 2000)}, index=idx)
    dr_indep = dv.diversification_ratio(indep, {"X": 0.5, "Y": 0.5})
    assert 1.3 < dr_indep < 1.5
    assert abs(dv.average_correlation(indep)) < 0.1


# ----------------------------------------- context-based helpers (performance)
def _mock_ctx():
    idx = pd.date_range("2022-01-01", periods=10, freq="D")
    pf = Portfolio.from_records([
        {"identifier": "AAA", "ticker": "AAA", "units": 10},
        {"identifier": "BBB", "ticker": "BBB", "units": 5},
    ], reporting_currency="CHF")
    pf.enrich({
        "AAA": Classification(ticker="AAA", asset_class="equity", native_currency="CHF"),
        "BBB": Classification(ticker="BBB", asset_class="fixed_income", native_currency="CHF"),
    })
    md = MarketData(
        reporting_currency="CHF",
        latest_prices={"AAA": 119.0, "BBB": 52.0},
        price_history={
            "AAA": pd.DataFrame({"close": np.linspace(100, 119, 10)}, index=idx),
            "BBB": pd.DataFrame({"close": np.linspace(50, 52, 10)}, index=idx),
        },
    )
    return SimpleNamespace(portfolio=pf, market_data=md)


def test_reporting_matrix_and_weights():
    ctx = _mock_ctx()
    rm = perf.reporting_return_matrix(ctx)
    assert list(rm.columns) == ["AAA", "BBB"]
    assert len(rm) == 9                          # 10 prices -> 9 returns

    weights = perf.holding_weights(ctx)
    # AAA: 10*119=1190; BBB: 5*52=260; total 1450.
    assert abs(weights["AAA"] - 1190 / 1450) < 1e-6
    assert abs(sum(weights.values()) - 1.0) < 1e-6


def test_efficient_frontier():
    from analytics.frontier import compute_frontier
    idx = pd.bdate_range("2018-01-01", periods=900)
    rng = np.random.default_rng(11)

    def walk(start, mu, sig):
        return pd.Series(start * np.exp(np.cumsum(rng.normal(mu, sig, len(idx)))), index=idx)

    pf = Portfolio.from_records([
        {"identifier": "AAA", "ticker": "AAA", "units": 10},
        {"identifier": "BBB", "ticker": "BBB", "units": 20},
        {"identifier": "CCC", "ticker": "CCC", "units": 15},
    ], reporting_currency="CHF")
    pf.enrich({t: Classification(ticker=t, asset_class="equity", native_currency="CHF")
               for t in ("AAA", "BBB", "CCC")})
    md = MarketData(
        reporting_currency="CHF",
        latest_prices={"AAA": 1.0, "BBB": 1.0, "CCC": 1.0},
        price_history={
            "AAA": walk(100, 0.0004, 0.013).to_frame("close"),
            "BBB": walk(50, 0.0002, 0.007).to_frame("close"),
            "CCC": walk(80, 0.0003, 0.010).to_frame("close"),
        },
    )
    ctx = SimpleNamespace(portfolio=pf, market_data=md)
    bench = walk(100, 0.0003, 0.009)

    res = compute_frontier(ctx, bench, risk_free=0.02, frequency=252, n_points=25)
    assert res is not None
    assert len(res.expected_returns) == 3
    assert len(res.frontier_vol) > 5 and len(res.frontier_vol) == len(res.frontier_ret)
    assert res.min_vol_point is not None
    assert res.current_point is not None
    # Frontier volatilities should be non-decreasing along the efficient (upper) arc.
    assert res.frontier_vol == sorted(res.frontier_vol) or res.frontier_vol[-1] >= res.frontier_vol[0]


def test_monte_carlo_simulation():
    from analytics import monte_carlo as mc
    idx = pd.date_range("2005-01-31", periods=240, freq="ME")

    def corr_returns(rho, seed):
        rng = np.random.default_rng(seed)
        v = 0.04
        cov = np.array([[v**2, rho * v**2], [rho * v**2, v**2]])
        L = np.linalg.cholesky(cov)
        z = rng.standard_normal((240, 2)) @ L.T + 0.005
        return pd.DataFrame({"A": z[:, 0], "B": z[:, 1]}, index=idx)

    weights = {"A": 0.5, "B": 0.5}

    res = mc.run_simulation(corr_returns(0.0, 1), weights, 1000.0,
                            pd.Timestamp("2024-12-31"), horizon_years=10, n_paths=4000, seed=7)
    assert res is not None
    assert len(res.dates) == res.steps + 1 == 121
    # Percentiles correctly ordered at the horizon.
    term = [res.percentiles[p][-1] for p in (5, 25, 50, 75, 95)]
    assert term == sorted(term)
    assert 0.0 <= res.prob_below_start <= 1.0
    assert len(res.terminal_values) == 4000

    # Higher positive correlation -> wider terminal spread for an equal-weight pair.
    hi = mc.run_simulation(corr_returns(0.9, 2), weights, 1000.0,
                           pd.Timestamp("2024-12-31"), 10, 4000, seed=7)
    lo = mc.run_simulation(corr_returns(-0.5, 3), weights, 1000.0,
                           pd.Timestamp("2024-12-31"), 10, 4000, seed=7)
    assert np.std(hi.terminal_values) > np.std(lo.terminal_values)


def test_simulate_paths_deterministic():
    from analytics import monte_carlo as mc
    mu = np.array([0.005, 0.004])
    cov = np.array([[0.0016, 0.0005], [0.0005, 0.0009]])
    w = np.array([0.6, 0.4])
    a = mc.simulate_paths(w, mu, cov, steps=24, n_paths=500, start_value=100.0, seed=42)
    b = mc.simulate_paths(w, mu, cov, steps=24, n_paths=500, start_value=100.0, seed=42)
    assert np.allclose(a, b)
    assert a.shape == (500, 25)
    assert np.all(a[:, 0] == 100.0)


def test_scenario_shock():
    from analytics import scenarios as sc
    pf = Portfolio.from_records([
        {"identifier": "EQ", "ticker": "EQ", "value": 1000},
        {"identifier": "FI", "ticker": "FI", "value": 1000},
    ], reporting_currency="CHF")
    pf.enrich({
        "EQ": Classification(ticker="EQ", asset_class="equity", native_currency="CHF"),
        "FI": Classification(ticker="FI", asset_class="fixed_income", native_currency="CHF"),
    })
    ctx = SimpleNamespace(portfolio=pf, market_data=MarketData("CHF"))

    res = sc.apply_shock(ctx, {"equity": -0.5, "fixed_income": 0.1})
    assert abs(res["before_total"] - 2000) < 1e-9
    assert abs(res["after_total"] - 1600) < 1e-9          # 500 + 1100
    assert abs(res["total_change"] + 400) < 1e-9
    assert abs(res["total_change_pct"] + 0.20) < 1e-9
    eq = next(r for r in res["by_asset_class"] if r["asset_class"] == "equity")
    assert abs(eq["after"] - 500) < 1e-9 and abs(eq["change_pct"] + 0.5) < 1e-9


def test_load_scenarios():
    from analytics import scenarios as sc
    scen = sc.load_scenarios("data/scenarios.yaml")
    ids = {s["id"] for s in scen}
    assert {"gfc_2008", "covid_2020", "rate_shock_2022"} <= ids
    assert all("shocks" in s for s in scen)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
