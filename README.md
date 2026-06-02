# Portfolio Analytics App

A locally-run web application for analysing, modifying, and simulating your investment
portfolio. Built with Streamlit and Yahoo Finance data. No coding required to use.

## What it does

**Current portfolio:** Total value, currency split, asset-class split, up to
five years of value history, risk ratios (tracking error, information ratio,
benchmark-relative return), drawdown, VaR/CVaR, rolling volatility, efficient
frontier (CAPM-implied returns), correlation matrix and diversification ratio.

**Forward-looking:** Correlated Monte Carlo simulation (with proxy-index
fallback for short-history assets), a workbench to change weights or add new
positions (with pro-rata rebalancing), an investment search/filter, named
historical stress scenarios, and a custom shock tool.

## Installation

To be added

## Running

To be added

## Notes on data

* Market data comes from Yahoo Finance via `yfinance`. ISINs are resolved to
  tickers using the free OpenFIGI API.
* Sector and ratio metadata is most complete for exchange-listed equities;
  ETF, bond and non-US security metadata may be partial. The app surfaces this
  caveat where relevant.
* Entering a **value** for a holding treats that figure as being in the
  reporting currency. Entering **units** values the holding from live prices.
