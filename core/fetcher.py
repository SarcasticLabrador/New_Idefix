"""The single point of contact with Yahoo Finance (via yfinance).

Nothing else in the application imports yfinance. Every network call passes
through this module, which:
  * checks the cache first and only fetches what is missing or stale,
  * batches price downloads to minimise the number of API calls,
  * normalises yfinance's inconsistent return shapes into tidy DataFrames,
  * is defensive: a single bad ticker never aborts the whole run.

All price series are returned in each security's NATIVE trading currency.
Currency conversion to the reporting currency is the job of core.portfolio,
using the FX series this module can also fetch.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from core.cache_manager import CacheManager


def _import_yfinance():
    """Lazy import so the module loads even where yfinance/network is absent."""
    try:
        import yfinance as yf  # noqa: WPS433 (intentional local import)
        return yf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "yfinance is not installed. Run `pip install -r requirements.txt`."
        ) from exc


class DataFetcher:
    def __init__(self, cache: CacheManager, history_years: int = 10,
                 max_batch_size: int = 50):
        self.cache = cache
        self.history_years = history_years
        self.max_batch_size = max_batch_size
        # Tickers that returned no data this run, so callers can surface them.
        self.failed_tickers: List[str] = []

    # =========================================================== price history
    def fetch_prices(self, tickers: Iterable[str]) -> Dict[str, pd.DataFrame]:
        """Return {ticker: DataFrame(['close'])} in native currency.

        Cached-and-fresh tickers are served from disk; the remainder are
        downloaded in batches and cached. Tickers Yahoo has no data for are
        recorded in ``self.failed_tickers`` and omitted from the result.
        """
        tickers = [t for t in dict.fromkeys(tickers) if t]  # de-dupe, keep order
        out: Dict[str, pd.DataFrame] = {}
        to_fetch: List[str] = []

        for t in tickers:
            cached = self.cache.get_prices(t)
            if cached is not None and not cached.empty:
                out[t] = cached
            else:
                to_fetch.append(t)

        for batch in _chunks(to_fetch, self.max_batch_size):
            fetched = self._download_batch(batch)
            for t in batch:
                df = fetched.get(t)
                if df is not None and not df.empty:
                    self.cache.set_prices(t, df)
                    out[t] = df
                else:
                    self.failed_tickers.append(t)
        return out

    def _download_batch(self, batch: List[str]) -> Dict[str, pd.DataFrame]:
        yf = _import_yfinance()
        if not batch:
            return {}
        period = f"{self.history_years}y"
        raw = yf.download(
            tickers=batch,
            period=period,
            interval="1d",
            auto_adjust=True,      # 'Close' is already split/dividend adjusted
            group_by="ticker",
            threads=True,
            progress=False,
        )
        return _extract_close_by_ticker(raw, batch)

    # ================================================================ metadata
    def fetch_metadata(self, tickers: Iterable[str]) -> Dict[str, dict]:
        """Return {ticker: metadata dict}. yfinance has no batch metadata
        endpoint, so this loops, but results are cached aggressively."""
        tickers = [t for t in dict.fromkeys(tickers) if t]
        out: Dict[str, dict] = {}
        missing: List[str] = []

        for t in tickers:
            cached = self.cache.get_metadata(t)
            if cached is not None:
                out[t] = cached
            else:
                missing.append(t)

        if missing:
            yf = _import_yfinance()
            for t in missing:
                info = self._safe_info(yf, t)
                self.cache.set_metadata(t, info)
                out[t] = info
        return out

    @staticmethod
    def _safe_info(yf, ticker: str) -> dict:
        """Fetch .info defensively, returning a minimal dict on any failure."""
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}
        # Keep only the fields we actually use, so the cache stays small and
        # stable across yfinance versions.
        keep = (
            "quoteType", "shortName", "longName", "sector", "industry",
            "category", "currency", "country", "region",
            "trailingPE", "priceToBook", "dividendYield", "marketCap",
            "fundFamily", "legalType",
        )
        slim = {k: info.get(k) for k in keep}
        slim["_ticker"] = ticker
        slim["_has_info"] = bool(info)
        return slim

    # ====================================================================== FX
    def fetch_fx_series(self, from_ccy: str, to_ccy: str) -> pd.Series:
        """Return a daily series R where amount_to = amount_from * R.

        Uses Yahoo's 'FROMTO=X' pair; falls back to the inverse pair if needed.
        Returns a constant 1.0 series when the currencies match.
        """
        from_ccy = (from_ccy or "").upper()
        to_ccy = (to_ccy or "").upper()
        if not from_ccy or from_ccy == to_ccy:
            # Caller can reindex this onto its own date axis; a scalar-like
            # series keyed on 'today' is enough as a sentinel.
            return pd.Series(dtype="float64", name=f"{from_ccy}{to_ccy}")

        direct = f"{from_ccy}{to_ccy}=X"
        df = self.fetch_prices([direct]).get(direct)
        if df is not None and not df.empty:
            return df["close"].rename(f"{from_ccy}{to_ccy}")

        inverse = f"{to_ccy}{from_ccy}=X"
        df = self.fetch_prices([inverse]).get(inverse)
        if df is not None and not df.empty:
            return (1.0 / df["close"]).rename(f"{from_ccy}{to_ccy}")

        return pd.Series(dtype="float64", name=f"{from_ccy}{to_ccy}")

    def latest_fx(self, from_ccy: str, to_ccy: str) -> Optional[float]:
        """Latest conversion rate (1 unit of from_ccy in to_ccy)."""
        if (from_ccy or "").upper() == (to_ccy or "").upper():
            return 1.0
        s = self.fetch_fx_series(from_ccy, to_ccy)
        if s is None or s.empty:
            return None
        return float(s.dropna().iloc[-1])

    # ============================================================== risk-free
    def fetch_risk_free(self, risk_free_ticker: str = "^IRX") -> Optional[float]:
        """Latest risk-free yield as a decimal (e.g. 0.052 for 5.2%).

        ^IRX is quoted in percent, so we divide by 100. Used ONLY for CAPM
        on the efficient frontier, and disclosed in the UI where it appears.
        """
        df = self.fetch_prices([risk_free_ticker]).get(risk_free_ticker)
        if df is None or df.empty:
            return None
        latest = float(df["close"].dropna().iloc[-1])
        return latest / 100.0


# --------------------------------------------------------------------- helpers
def _chunks(seq: List[str], size: int):
    for i in range(0, len(seq), max(1, size)):
        yield seq[i:i + size]


def _extract_close_by_ticker(raw: pd.DataFrame, batch: List[str]) -> Dict[str, pd.DataFrame]:
    """Normalise yfinance's many return shapes into {ticker: DataFrame(['close'])}.

    yfinance returns:
      * a flat OHLCV frame for a single ticker, or
      * a column MultiIndex for many tickers, whose level order depends on the
        group_by argument and the yfinance version.
    We handle all of these robustly.
    """
    result: Dict[str, pd.DataFrame] = {}
    if raw is None or len(raw) == 0:
        return result

    # Single-ticker case: flat columns containing 'Close'.
    if not isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns and len(batch) == 1:
            s = raw["Close"].dropna()
            if not s.empty:
                result[batch[0]] = s.to_frame("close")
        return result

    # Multi-ticker case: figure out which level holds the ticker symbols.
    lvl0 = set(raw.columns.get_level_values(0))
    lvl1 = set(raw.columns.get_level_values(1))
    batch_set = set(batch)

    if batch_set & lvl0:
        ticker_level, field_level = 0, 1
    elif batch_set & lvl1:
        ticker_level, field_level = 1, 0
    else:
        return result

    for t in batch:
        try:
            if ticker_level == 0:
                sub = raw[t]
            else:
                sub = raw.xs(t, axis=1, level=ticker_level)
        except (KeyError, TypeError):
            continue
        if isinstance(sub, pd.DataFrame) and "Close" in sub.columns:
            s = sub["Close"].dropna()
        elif isinstance(sub, pd.Series):
            s = sub.dropna()
        else:
            continue
        if not s.empty:
            result[t] = s.to_frame("close")
    return result
