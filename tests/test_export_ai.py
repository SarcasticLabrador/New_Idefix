"""Tests for Phase 8 export and the AI report (pure parts; client mocked)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from core.portfolio import Portfolio, MarketData
from core.classifier import Classification
from export.csv_exporter import holdings_csv, metrics_csv, holdings_dataframe
from export.pdf_exporter import build_pdf
from ai.context import build_report_context
from ai.prompts import build_user_prompt, SYSTEM_PROMPT
from ai.report import generate_report

CONFIG = {"analytics": {"var_confidence": 0.95, "trading_days_per_year": 252}}


def _mock_ctx():
    idx = pd.date_range("2021-01-01", periods=400, freq="D")
    rng = np.random.default_rng(3)

    def walk(s, mu, sig):
        return pd.Series(s * np.exp(np.cumsum(rng.normal(mu, sig, len(idx)))), index=idx)

    pf = Portfolio.from_records([
        {"identifier": "AAPL", "ticker": "AAPL", "units": 10},
        {"identifier": "MSFT", "ticker": "MSFT", "units": 5},
    ], reporting_currency="CHF")
    pf.enrich({
        "AAPL": Classification(ticker="AAPL", asset_class="equity",
                               native_currency="CHF", name="Apple"),
        "MSFT": Classification(ticker="MSFT", asset_class="equity",
                               native_currency="CHF", name="Microsoft"),
    })
    md = MarketData(
        reporting_currency="CHF",
        latest_prices={"AAPL": float(walk(150, 0, 0.0).iloc[-1]), "MSFT": 300.0},
        price_history={"AAPL": walk(150, 0.0004, 0.013).to_frame("close"),
                       "MSFT": walk(300, 0.0003, 0.012).to_frame("close")},
    )
    return SimpleNamespace(portfolio=pf, market_data=md)


# --------------------------------------------------------------------- export
def test_csv_export():
    ctx = _mock_ctx()
    df = holdings_dataframe(ctx)
    assert {"ticker", "asset_class", "weight_pct"} <= set(df.columns)
    csv = holdings_csv(ctx)
    assert csv.splitlines()[0].startswith("identifier,ticker,name")
    assert "AAPL" in csv
    mcsv = metrics_csv(ctx, CONFIG)
    assert "metric,value" in mcsv and "Annualised volatility" in mcsv


def test_pdf_export():
    ctx = _mock_ctx()
    pdf = build_pdf(ctx, CONFIG, ai_text="## Overview\nA test summary.")
    assert isinstance(pdf, bytes) and pdf[:4] == b"%PDF" and len(pdf) > 1000


# ------------------------------------------------------------------------- ai
def test_report_context_and_gaps():
    ctx = _mock_ctx()
    context = build_report_context(ctx, CONFIG)
    assert context["positions"] == 2
    assert context["largest_asset_class"] == "Equity"
    # Equity-only portfolio -> fixed income, real estate, etc. show as gaps.
    assert "Fixed Income" in context["gaps"]
    assert len(context["top_holdings"]) == 2


def test_user_prompt_contains_figures():
    ctx = _mock_ctx()
    context = build_report_context(ctx, CONFIG)
    prompt = build_user_prompt(context)
    assert "Total value" in prompt and "Allocation by asset class" in prompt
    assert "Diversification ratio" in prompt


def test_generate_report_with_mock_client():
    ctx = _mock_ctx()
    captured = {}

    class MockClient:
        def generate(self, system, user):
            captured["system"] = system
            captured["user"] = user
            return "## Overview\nLooks fine."

    out = generate_report(ctx, CONFIG, MockClient())
    assert out.startswith("## Overview")
    assert captured["system"] == SYSTEM_PROMPT
    assert "Total value" in captured["user"]


def test_effective_n():
    from analytics.diversification import effective_n
    # Perfectly equal 4-way -> 4.
    assert abs(effective_n({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}) - 4.0) < 1e-9
    # 100% in one -> 1.
    assert abs(effective_n({"A": 1.0, "B": 0.0}) - 1.0) < 1e-9
    # Concentrated 2-asset: 80/20 -> 1/(0.64+0.04) = 1/0.68 ~ 1.47
    assert abs(effective_n({"A": 0.8, "B": 0.2}) - (1.0 / (0.64 + 0.04))) < 1e-9


def test_markdown_exporter():
    from export.markdown_exporter import build_report_markdown
    ctx = _mock_ctx()
    md = build_report_markdown(ctx, CONFIG)
    for section in ("Portfolio Analysis Report", "Portfolio Snapshot",
                    "Risk Metrics", "Tail Risk", "Benchmark Comparison",
                    "Diversification", "Currency Exposure", "Asset-class Breakdown"):
        assert section in md, f"Missing section: {section}"
    assert "Sharpe" in md         # present but noted as omitted
    assert "not investment advice" in md


def test_pdf_with_bench_and_rf():
    from export.pdf_exporter import build_pdf
    ctx = _mock_ctx()
    # Bench series: a simple synthetic series.
    bench = pd.Series([1.0, 1.01, 1.02, 1.015, 1.03],
                      index=pd.date_range("2023-01-01", periods=5, freq="D"))
    pdf = build_pdf(ctx, CONFIG, ai_text=None,
                    bench_series=bench, bench_label="TEST", rf=0.045)
    assert isinstance(pdf, bytes) and pdf[:4] == b"%PDF"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
