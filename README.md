# Portfolio Analytics App

A locally-run web application for analysing, modifying, and simulating your investment
portfolio. Built with Streamlit and Yahoo Finance data. No coding required to use.

## What it does

**Current portfolio:** total value, currency split, asset-class split, up to
five years of value history, risk ratios (tracking error, information ratio,
benchmark-relative return), drawdown, VaR/CVaR, rolling volatility, efficient
frontier (CAPM-implied returns), correlation matrix and diversification ratio.

**Forward-looking:** correlated Monte Carlo simulation (with proxy-index
fallback for short-history assets), a workbench to change weights or add new
positions (with pro-rata rebalancing), an investment search/filter, named
historical stress scenarios, and a custom shock tool.

## Installation

Requires **Python 3.10+**.

```bash
# from the project root
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
streamlit run app.py
```

This opens the app in your browser. Each user runs their own copy on their own
machine; there is no shared server, login, or database.

## Configuration

All tunable settings live in `config.yaml` (reporting currency, default
benchmark, cache lifetimes, Monte Carlo settings, etc.). Edit that file — no
code changes needed. The reporting currency defaults to **CHF**.

The Monte Carlo proxy-index map lives in `data/proxy_map.yaml` and is
human-editable.

## Notes on data

* Market data comes from Yahoo Finance via `yfinance`. ISINs are resolved to
  tickers using the free OpenFIGI API.
* Sector and ratio metadata is most complete for exchange-listed equities;
  ETF, bond and non-US security metadata may be partial. The app surfaces this
  caveat where relevant.
* Entering a **value** for a holding treats that figure as being in the
  reporting currency. Entering **units** values the holding from live prices.

## Cache

Downloaded data is cached under `cache/` so reopening the app during the day
makes no extra calls. The cache is fully disposable — delete the folder to force
a clean re-fetch.

## AI report & deployment

The AI report is optional and off until a key is provided. The key is **never**
entered in the app:

* **Local use:** set `GEMINI_API_KEY` as an environment variable, or in
  `.streamlit/secrets.toml`.
* **Public deployment (Streamlit Community Cloud):** put `GEMINI_API_KEY` in the
  app's Secrets so it stays server-side and is never sent to the browser. Deploy
  from a public GitHub repo; the key lives in Secrets, not the code.
* **Shared key kept fully server-side:** set `ai.provider: proxy` and
  `ai.proxy_url` in `config.yaml` to route generation through a small backend
  that holds the key (so end users can never reach it). The backend itself is a
  separate, optional deployment.

The model name is set in `config.yaml` (`ai.model`); update it to a current
Gemini model as needed.
