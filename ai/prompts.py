"""Prompt construction for the AI report. The user message contains the
pre-computed figures; the system prompt forbids inventing numbers."""
from __future__ import annotations

from utils.formatting import format_money, format_percent, format_number

SYSTEM_PROMPT = (
    "You are a portfolio analyst writing a concise, plain-language summary for a "
    "non-specialist investor. Use ONLY the figures provided below; never invent or "
    "compute new numbers, and do not name specific securities to buy. Write in "
    "neutral, descriptive language. Organise the report under these markdown "
    "headings: '## Overview', '## Diversification', '## Risk and return', "
    "'## Concentration', '## Potential gaps'. In 'Potential gaps', for any missing "
    "asset class, suggest the investor explore that exposure using the app's "
    "'Find new investments' search filtered to that asset class \u2014 do not name "
    "tickers. Keep the whole report under ~350 words. End with one sentence noting "
    "this is descriptive information, not financial advice."
)


def build_user_prompt(context: dict) -> str:
    ccy = context["reporting_currency"]
    lines = []
    lines.append(f"Reporting currency: {ccy}")
    lines.append(f"Total value: {format_money(context['total_value'], ccy)}")
    lines.append(f"Number of positions: {context['positions']}")
    lines.append(f"Historical annualised return: {format_percent(context['ann_return'])}")
    lines.append(f"Annualised volatility: {format_percent(context['volatility'])}")
    lines.append(f"Maximum drawdown: {format_percent(context['max_drawdown'])}")
    lines.append(f"Daily VaR (95%): {format_percent(context['var'])}")
    lines.append(f"Diversification ratio: {format_number(context['div_ratio'], 2)}")

    ac = ", ".join(f"{k} {format_percent(v)}" for k, v in
                   sorted(context["asset_class"].items(), key=lambda x: -x[1]))
    lines.append(f"Allocation by asset class: {ac}")

    cur = ", ".join(f"{k} {format_percent(v)}" for k, v in
                    sorted(context["currency_split"].items(), key=lambda x: -x[1]))
    lines.append(f"Allocation by currency: {cur}")

    if context["largest_position"]:
        lp = context["largest_position"]
        lines.append(f"Largest position: {lp['name']} ({format_percent(lp['weight'])})")
    lines.append(f"Largest asset class: {context['largest_asset_class']}")

    top = "; ".join(f"{h['name']} {format_percent(h['weight'])}"
                    for h in context["top_holdings"])
    lines.append(f"Top holdings: {top}")
    lines.append(f"Asset classes with little or no exposure: "
                 f"{', '.join(context['gaps']) if context['gaps'] else 'none'}")

    return "Portfolio figures:\n" + "\n".join(lines)
