"""Orchestration for the AI report: context -> prompt -> client -> text."""
from __future__ import annotations

from ai.context import build_report_context
from ai.prompts import SYSTEM_PROMPT, build_user_prompt


def generate_report(ctx, config: dict, client) -> str:
    """Build the report context, prompt the supplied client, and return text."""
    context = build_report_context(ctx, config)
    user = build_user_prompt(context)
    return client.generate(SYSTEM_PROMPT, user)
