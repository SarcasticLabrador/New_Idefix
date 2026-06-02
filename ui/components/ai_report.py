"""AI portfolio report (opt-in). The API key is read from Streamlit secrets or
the environment - never entered or shown in the UI. If no key/provider is
configured, the feature stays disabled with guidance."""
from __future__ import annotations

import hashlib
import os

import streamlit as st

from ai.client import build_client
from ai.report import generate_report
from analytics.performance import holding_weights


def _get_api_key() -> str | None:
    try:
        key = st.secrets.get("GEMINI_API_KEY")  # type: ignore[attr-defined]
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


def _portfolio_hash(ctx) -> str:
    parts = sorted(f"{t}:{round(w, 4)}" for t, w in holding_weights(ctx).items())
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def render_ai_report(ctx, config: dict) -> None:
    st.subheader("AI portfolio report")
    aicfg = config.get("ai", {})
    provider = aicfg.get("provider", "gemini")
    model = aicfg.get("model", "gemini-1.5-flash")
    proxy_url = aicfg.get("proxy_url")

    st.caption(
        "Generates a written summary of your portfolio using an AI model. Your "
        "portfolio's composition and computed metrics are sent to the provider "
        "only when you click generate. The model interprets the figures we "
        "compute; it does not calculate or recommend specific securities."
    )

    api_key = _get_api_key() if provider == "gemini" else None
    client = build_client(provider, api_key, model, proxy_url)
    if client is None:
        st.info(
            "The AI report isn't configured. To enable it, set a `GEMINI_API_KEY` "
            "in Streamlit secrets or as an environment variable (or configure a "
            "proxy URL in `config.yaml`). No key is ever entered in the app."
        )
        return

    h = _portfolio_hash(ctx)
    cache_key = f"ai_report_{h}"

    if st.button("Generate report", type="primary"):
        try:
            with st.spinner("Generating report..."):
                st.session_state[cache_key] = generate_report(ctx, config, client)
        except Exception as exc:
            st.error(f"Could not generate the report: {exc}")

    text = st.session_state.get(cache_key)
    if text:
        st.markdown(text)
        st.caption("AI-generated from your portfolio's computed figures; "
                   "descriptive information, not financial advice.")
