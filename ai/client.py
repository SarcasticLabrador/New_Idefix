"""Swappable LLM client for the AI report.

Two implementations:
  * GeminiClient - calls Google's Generative Language API directly with a key.
  * ProxyClient  - posts to a backend that holds the key server-side (the
                   deferred hosted-proxy deployment, so end users never see it).

This module is pure of Streamlit. The UI supplies the key (read from secrets or
environment) and builds the client. If no client can be built, the AI report
feature simply stays disabled.
"""
from __future__ import annotations

from typing import Optional, Protocol


class LLMClient(Protocol):
    def generate(self, system: str, user: str) -> str: ...


def _import_requests():
    import requests
    return requests


class GeminiClient:
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash",
                 temperature: float = 0.3):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature

    def generate(self, system: str, user: str) -> str:
        requests = _import_requests()
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent?key={self.api_key}")
        body = {
            "contents": [{"parts": [{"text": f"{system}\n\n{user}"}]}],
            "generationConfig": {"temperature": self.temperature},
        }
        resp = requests.post(url, json=body, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected response from Gemini: {data}") from exc


class ProxyClient:
    """Posts {system, user} to a backend that holds the API key server-side."""
    def __init__(self, proxy_url: str):
        self.proxy_url = proxy_url

    def generate(self, system: str, user: str) -> str:
        requests = _import_requests()
        resp = requests.post(self.proxy_url, json={"system": system, "user": user},
                             timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data.get("text", "")


def build_client(provider: str, api_key: Optional[str], model: str,
                 proxy_url: Optional[str]) -> Optional[LLMClient]:
    """Construct a client from config + key, or None if not configurable."""
    if provider == "proxy" and proxy_url:
        return ProxyClient(proxy_url)
    if provider == "gemini" and api_key:
        return GeminiClient(api_key, model=model)
    return None
