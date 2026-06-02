"""Resolve user identifiers (ISIN or ticker) to Yahoo-Finance-compatible symbols.

Tickers are passed through unchanged. ISINs are resolved via the free OpenFIGI
mapping API. The awkward part is that OpenFIGI returns an exchange code (e.g.
"GY", "LN", "SW") rather than a Yahoo symbol, so we map those to Yahoo's
exchange suffixes (".DE", ".L", ".SW"). This mapping is necessarily incomplete;
where we are unsure we return several candidate symbols and let the input layer
confirm which one actually returns price data.

Network access here is OpenFIGI only (api.openfigi.com). Results are cached.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from core.cache_manager import CacheManager
from utils.validation import classify_identifier

OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"

# OpenFIGI exchange code -> Yahoo Finance suffix. "" means a bare US symbol.
# Deliberately covers the major venues; extend as needed.
_EXCH_TO_YAHOO_SUFFIX = {
    "US": "", "UN": "", "UQ": "", "UP": "", "UA": "", "UR": "",  # US venues
    "LN": ".L",            # London
    "GY": ".DE", "GF": ".F", "GR": ".DE",   # Germany (Xetra / Frankfurt)
    "FP": ".PA",           # Paris
    "NA": ".AS",           # Amsterdam
    "BB": ".BR",           # Brussels
    "SM": ".MC",           # Madrid
    "IM": ".MI",           # Milan
    "SW": ".SW", "VX": ".SW",   # SIX Swiss
    "SS": ".ST",           # Stockholm
    "DC": ".CO",           # Copenhagen
    "NO": ".OL",           # Oslo
    "FH": ".HE",           # Helsinki
    "LI": ".L",            # London Intl
    "PL": ".LS",           # Lisbon
    "AV": ".VI",           # Vienna
    "JP": ".T", "JT": ".T",     # Tokyo
    "HK": ".HK",           # Hong Kong
    "AT": ".AX",           # Australia (ASX)
    "CN": ".TO", "CT": ".TO",   # Toronto
}


@dataclass
class ResolvedSecurity:
    identifier: str                 # the raw user input
    id_type: str                    # 'isin' | 'ticker' | 'unknown'
    resolved_ticker: Optional[str]  # best-guess Yahoo symbol
    candidates: List[str] = field(default_factory=list)
    name: Optional[str] = None
    source: str = "passthrough"     # 'passthrough' | 'openfigi' | 'cache'
    error: Optional[str] = None

    def as_dict(self) -> dict:
        return asdict(self)


def _import_requests():
    try:
        import requests
        return requests
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("The 'requests' package is required for ISIN resolution.") from exc


class SecurityResolver:
    def __init__(self, cache: CacheManager, openfigi_api_key: Optional[str] = None):
        self.cache = cache
        self.api_key = openfigi_api_key
        # Keyless tier allows 10 jobs per request; a key raises this to 100.
        self.batch_size = 100 if openfigi_api_key else 10

    # ------------------------------------------------------------------ single
    def resolve(self, identifier: str) -> ResolvedSecurity:
        return self.resolve_many([identifier])[identifier]

    # -------------------------------------------------------------- many (fast)
    def resolve_many(self, identifiers: List[str]) -> Dict[str, ResolvedSecurity]:
        """Resolve a list of identifiers, batching ISIN lookups to OpenFIGI.

        Tickers resolve instantly; cached ISINs are reused; only the remaining
        ISINs hit the network, in batches.
        """
        results: Dict[str, ResolvedSecurity] = {}
        isins_to_query: List[str] = []

        for raw in identifiers:
            ident = (raw or "").strip()
            kind = classify_identifier(ident)

            if kind == "ticker":
                results[raw] = ResolvedSecurity(
                    identifier=raw, id_type="ticker",
                    resolved_ticker=ident.upper(), source="passthrough",
                )
            elif kind == "isin":
                cached = self.cache.get_resolution(ident.upper())
                if cached is not None:
                    results[raw] = ResolvedSecurity(**{**cached, "source": "cache"})
                else:
                    isins_to_query.append(ident.upper())
                    results[raw] = None  # placeholder; filled below
            else:
                results[raw] = ResolvedSecurity(
                    identifier=raw, id_type="unknown", resolved_ticker=None,
                    error="Not a valid ISIN or recognisable ticker.",
                )

        if isins_to_query:
            resolved = self._query_openfigi(isins_to_query)
            for raw in identifiers:
                if results.get(raw) is None:
                    isin = (raw or "").strip().upper()
                    rec = resolved.get(isin) or ResolvedSecurity(
                        identifier=raw, id_type="isin", resolved_ticker=None,
                        error="No OpenFIGI match found.",
                    )
                    rec.identifier = raw
                    results[raw] = rec
                    self.cache.set_resolution(isin, rec.as_dict())

        return results

    # -------------------------------------------------------------- OpenFIGI
    def _query_openfigi(self, isins: List[str]) -> Dict[str, ResolvedSecurity]:
        requests = _import_requests()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-OPENFIGI-APIKEY"] = self.api_key

        out: Dict[str, ResolvedSecurity] = {}
        for batch in _chunks(isins, self.batch_size):
            jobs = [{"idType": "ID_ISIN", "idValue": isin} for isin in batch]
            try:
                resp = requests.post(OPENFIGI_URL, json=jobs, headers=headers, timeout=20)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                for isin in batch:
                    out[isin] = ResolvedSecurity(
                        identifier=isin, id_type="isin", resolved_ticker=None,
                        source="openfigi", error=f"OpenFIGI request failed: {exc}",
                    )
                continue

            for isin, job_result in zip(batch, payload):
                out[isin] = self._parse_job(isin, job_result)
        return out

    @staticmethod
    def _parse_job(isin: str, job_result: dict) -> ResolvedSecurity:
        data = (job_result or {}).get("data")
        if not data:
            return ResolvedSecurity(
                identifier=isin, id_type="isin", resolved_ticker=None,
                source="openfigi",
                error=(job_result or {}).get("warning") or "No match.",
            )
        candidates: List[str] = []
        name: Optional[str] = None
        for entry in data:
            ticker = entry.get("ticker")
            exch = entry.get("exchCode", "")
            name = name or entry.get("name")
            if not ticker:
                continue
            suffix = _EXCH_TO_YAHOO_SUFFIX.get(exch)
            if suffix is not None:
                yahoo = f"{ticker}{suffix}"
                if yahoo not in candidates:
                    candidates.append(yahoo)
        # Always keep the bare ticker as a last-resort candidate.
        bare = data[0].get("ticker")
        if bare and bare not in candidates:
            candidates.append(bare)

        return ResolvedSecurity(
            identifier=isin, id_type="isin",
            resolved_ticker=candidates[0] if candidates else None,
            candidates=candidates, name=name, source="openfigi",
            error=None if candidates else "No usable ticker in OpenFIGI result.",
        )


def _chunks(seq: List[str], size: int):
    for i in range(0, len(seq), max(1, size)):
        yield seq[i:i + size]
