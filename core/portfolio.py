"""Portfolio data model and valuation math.

Design rule: this module is PURE. It never calls the fetcher or the network.
Instead, valuation methods accept a ``MarketData`` bundle that an orchestration
layer (the UI in later phases) populates via core.fetcher. This keeps the maths
unit-testable with mock data and free of I/O.

Holdings & currency
-------------------
Per the agreed input model, each holding carries EXACTLY ONE of:
  * units  - a number of shares/units, or
  * value  - a market value expressed in the REPORTING currency.

For a 'units' holding, value = units x native_price x FX(native -> reporting).
For a 'value' holding, the entered figure is the reporting-currency value
directly; implied units are back-derived (value / (native_price x FX)) so that
historical value can be reconstructed on the assumption of constant units.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from utils.validation import validate_holding_quantity


# --------------------------------------------------------------------- holding
@dataclass
class Holding:
    identifier: str                     # raw user input (ISIN or ticker)
    ticker: str                         # resolved Yahoo symbol
    quantity_type: str                  # 'units' | 'value'
    quantity: float                     # units count, or value in reporting ccy

    # Enrichment (filled by Portfolio.enrich from classifications):
    name: Optional[str] = None
    wrapper_type: Optional[str] = None
    asset_class: Optional[str] = None
    region: Optional[str] = None
    sector: Optional[str] = None
    native_currency: Optional[str] = None
    confidence: str = "low"
    needs_review: bool = False
    notes: List[str] = field(default_factory=list)


# ----------------------------------------------------------------- market data
@dataclass
class MarketData:
    """Everything the valuation maths needs, fetched once by the orchestrator."""
    reporting_currency: str
    latest_prices: Dict[str, float] = field(default_factory=dict)        # ticker -> native price
    price_history: Dict[str, pd.DataFrame] = field(default_factory=dict)  # ticker -> DF['close'] native
    fx_latest: Dict[str, float] = field(default_factory=dict)            # native_ccy -> rate(native->reporting)
    fx_history: Dict[str, pd.Series] = field(default_factory=dict)       # native_ccy -> rate series

    def fx_rate(self, native_ccy: Optional[str]) -> Optional[float]:
        if not native_ccy or native_ccy == self.reporting_currency:
            return 1.0
        return self.fx_latest.get(native_ccy)

    def fx_series(self, native_ccy: Optional[str], index: pd.Index) -> pd.Series:
        """FX series aligned to *index* (forward-filled). 1.0 if same currency."""
        if not native_ccy or native_ccy == self.reporting_currency:
            return pd.Series(1.0, index=index)
        s = self.fx_history.get(native_ccy)
        if s is None or s.empty:
            return pd.Series(dtype="float64", index=index)
        return s.reindex(index.union(s.index)).ffill().reindex(index)


# ------------------------------------------------------------------- portfolio
class Portfolio:
    def __init__(self, reporting_currency: str = "CHF"):
        self.reporting_currency = reporting_currency
        self.holdings: List[Holding] = []

    # ---- construction -------------------------------------------------------
    @classmethod
    def from_records(cls, records: List[dict], reporting_currency: str = "CHF") -> "Portfolio":
        """Build a portfolio from a list of dicts.

        Each record needs: 'identifier', 'ticker', and exactly one of
        'units' or 'value'. Raises ValueError (with the offending identifier)
        on any invalid record.
        """
        pf = cls(reporting_currency)
        for rec in records:
            units = rec.get("units")
            value = rec.get("value")
            try:
                validate_holding_quantity(units, value)
            except ValueError as exc:
                raise ValueError(f"{rec.get('identifier', '?')}: {exc}") from exc
            if units is not None:
                qtype, qty = "units", float(units)
            else:
                qtype, qty = "value", float(value)
            pf.holdings.append(Holding(
                identifier=rec.get("identifier", rec.get("ticker", "")),
                ticker=rec["ticker"],
                quantity_type=qtype,
                quantity=qty,
            ))
        return pf

    def enrich(self, classifications: Dict[str, "object"]) -> None:
        """Attach classification fields (keyed by ticker) onto each holding."""
        for h in self.holdings:
            c = classifications.get(h.ticker)
            if c is None:
                continue
            h.name = getattr(c, "name", None) or h.ticker
            h.wrapper_type = getattr(c, "wrapper_type", None)
            h.asset_class = getattr(c, "asset_class", None)
            h.region = getattr(c, "region", None)
            h.sector = getattr(c, "sector", None)
            h.native_currency = getattr(c, "native_currency", None) or self.reporting_currency
            h.confidence = getattr(c, "confidence", "low")
            h.needs_review = getattr(c, "needs_review", False)

    # ---- requirements for the orchestrator ----------------------------------
    def required_tickers(self) -> List[str]:
        return list(dict.fromkeys(h.ticker for h in self.holdings if h.ticker))

    def required_fx_currencies(self) -> List[str]:
        """Native currencies that differ from the reporting currency."""
        ccys = {
            h.native_currency for h in self.holdings
            if h.native_currency and h.native_currency != self.reporting_currency
        }
        return sorted(ccys)

    # ---- valuation ----------------------------------------------------------
    def holding_value(self, h: Holding, md: MarketData) -> Optional[float]:
        """Current value of a single holding in the reporting currency."""
        if h.quantity_type == "value":
            return h.quantity  # already in reporting currency
        price = md.latest_prices.get(h.ticker)
        fx = md.fx_rate(h.native_currency)
        if price is None or fx is None:
            return None
        return h.quantity * price * fx

    def implied_units(self, h: Holding, md: MarketData) -> Optional[float]:
        """Units for any holding, back-deriving them for 'value' holdings."""
        if h.quantity_type == "units":
            return h.quantity
        price = md.latest_prices.get(h.ticker)
        fx = md.fx_rate(h.native_currency)
        if not price or fx is None:
            return None
        return h.quantity / (price * fx)

    def current_values(self, md: MarketData) -> Dict[int, Optional[float]]:
        """Map holding index -> current reporting-currency value (None if unvalued)."""
        return {i: self.holding_value(h, md) for i, h in enumerate(self.holdings)}

    def total_value(self, md: MarketData) -> float:
        return float(sum(v for v in self.current_values(md).values() if v is not None))

    def weights(self, md: MarketData) -> Dict[int, Optional[float]]:
        total = self.total_value(md)
        values = self.current_values(md)
        if total <= 0:
            return {i: None for i in values}
        return {i: (v / total if v is not None else None) for i, v in values.items()}

    # ---- breakdowns ---------------------------------------------------------
    def currency_breakdown(self, md: MarketData) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for h in self.holdings:
            v = self.holding_value(h, md)
            if v is None:
                continue
            ccy = h.native_currency or self.reporting_currency
            out[ccy] = out.get(ccy, 0.0) + v
        return out

    def asset_class_breakdown(self, md: MarketData) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for h in self.holdings:
            v = self.holding_value(h, md)
            if v is None:
                continue
            ac = h.asset_class or "other"
            out[ac] = out.get(ac, 0.0) + v
        return out

    # ---- historical reconstruction ------------------------------------------
    def holding_value_frame(self, md: MarketData) -> pd.DataFrame:
        """Per-ticker reporting-currency value series over time.

        Each column is value(t) = implied_units x native_price(t) x
        FX(native->reporting)(t) for that ticker, summing any holdings that
        share a ticker. Because units are constant, the column's percentage
        changes equal the asset's reporting-currency (FX-inclusive) returns,
        which is what the correlation and diversification maths consume.
        Holdings without usable price history are omitted.
        """
        cols: Dict[str, pd.Series] = {}
        for h in self.holdings:
            units = self.implied_units(h, md)
            hist = md.price_history.get(h.ticker)
            if units is None or hist is None or hist.empty:
                continue
            price = hist["close"]
            fx = md.fx_series(h.native_currency, price.index)
            series = price * fx * units
            if h.ticker in cols:
                cols[h.ticker] = cols[h.ticker].add(series, fill_value=0)
            else:
                cols[h.ticker] = series
        if not cols:
            return pd.DataFrame()
        return pd.concat(cols, axis=1).sort_index()

    def historical_value_series(self, md: MarketData) -> pd.Series:
        """Reconstruct total portfolio value over time, in the reporting currency.

        Sums the per-ticker value frame after aligning on the latest common
        inception date across the included holdings.
        """
        frame = self.holding_value_frame(md)
        if frame.empty:
            return pd.Series(dtype="float64")
        frame = frame.ffill().dropna()  # start at the latest common inception
        return frame.sum(axis=1).rename("portfolio_value")
