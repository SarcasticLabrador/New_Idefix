"""File-based cache for price history, asset metadata and ISIN resolutions.

Design goals
------------
* Survive between sessions so an app reopened during the day makes no extra
  Yahoo Finance calls (see config: cache.price_ttl_hours).
* Be fully disposable: deleting the cache directory forces a clean re-fetch.
* Be the ONLY place that knows how cached data is stored on disk. The fetcher
  asks this module what is fresh; nothing else reads the cache directly.

Storage layout (under <cache.directory>):
    prices/<safe_ticker>.parquet      adjusted price history, one file per ticker
    metadata/<safe_ticker>.json       quoteType/sector/currency/etc.
    resolutions/<safe_id>.json        ISIN -> resolved ticker records
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from utils.validation import safe_filename


class CacheManager:
    def __init__(self, base_dir: str | Path, price_ttl_hours: float,
                 metadata_ttl_days: float, resolution_ttl_days: float):
        self.base = Path(base_dir)
        self.prices_dir = self.base / "prices"
        self.metadata_dir = self.base / "metadata"
        self.resolutions_dir = self.base / "resolutions"
        for d in (self.prices_dir, self.metadata_dir, self.resolutions_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.price_ttl_s = price_ttl_hours * 3600.0
        self.metadata_ttl_s = metadata_ttl_days * 86400.0
        self.resolution_ttl_s = resolution_ttl_days * 86400.0

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _age_seconds(path: Path) -> float:
        return time.time() - path.stat().st_mtime

    def _fresh(self, path: Path, ttl_s: float) -> bool:
        return path.exists() and self._age_seconds(path) < ttl_s

    # ------------------------------------------------------------------ prices
    def _price_path(self, ticker: str) -> Path:
        return self.prices_dir / f"{safe_filename(ticker)}.parquet"

    def price_is_fresh(self, ticker: str) -> bool:
        return self._fresh(self._price_path(ticker), self.price_ttl_s)

    def get_prices(self, ticker: str) -> Optional[pd.DataFrame]:
        """Return cached price history if present AND fresh, else None."""
        path = self._price_path(ticker)
        if not self._fresh(path, self.price_ttl_s):
            return None
        try:
            return pd.read_parquet(path)
        except Exception:
            # Corrupt cache entry - treat as a miss and let it be refetched.
            return None

    def set_prices(self, ticker: str, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return
        path = self._price_path(ticker)
        try:
            df.to_parquet(path)
        except Exception:
            # Never let a cache-write failure break the run.
            pass

    # --------------------------------------------------------------- metadata
    def _meta_path(self, ticker: str) -> Path:
        return self.metadata_dir / f"{safe_filename(ticker)}.json"

    def metadata_is_fresh(self, ticker: str) -> bool:
        return self._fresh(self._meta_path(ticker), self.metadata_ttl_s)

    def get_metadata(self, ticker: str) -> Optional[dict]:
        path = self._meta_path(ticker)
        if not self._fresh(path, self.metadata_ttl_s):
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def set_metadata(self, ticker: str, data: dict) -> None:
        if data is None:
            return
        try:
            self._meta_path(ticker).write_text(
                json.dumps(data, default=str), encoding="utf-8"
            )
        except Exception:
            pass

    # ------------------------------------------------------------ resolutions
    def _resolution_path(self, identifier: str) -> Path:
        return self.resolutions_dir / f"{safe_filename(identifier)}.json"

    def get_resolution(self, identifier: str) -> Optional[dict]:
        path = self._resolution_path(identifier)
        if not self._fresh(path, self.resolution_ttl_s):
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def set_resolution(self, identifier: str, record: dict) -> None:
        if record is None:
            return
        try:
            self._resolution_path(identifier).write_text(
                json.dumps(record, default=str), encoding="utf-8"
            )
        except Exception:
            pass

    # -------------------------------------------------------------- utilities
    def clear(self) -> None:
        """Delete every cached file (prices, metadata, resolutions)."""
        for d in (self.prices_dir, self.metadata_dir, self.resolutions_dir):
            for f in d.glob("*"):
                try:
                    f.unlink()
                except OSError:
                    pass
