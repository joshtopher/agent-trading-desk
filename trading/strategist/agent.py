"""The strategist agent: writes one new strategy file per round."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass

from agentcall import call_agent

from trading.strategies import interface

FAMILIES = {
    "dip_buying": "buy pullbacks or oversold days, usually in an uptrend (mean reversion)",
    "trend_following": "stay long while a trend holds, e.g. moving averages or slope",
    "breakout": "new highs, channel or range breaks, volatility squeezes resolving",
    "time_series_momentum": "the stock's own return over weeks or months predicts more",
    "cross_sectional_momentum": "hold stocks that rank high against the others (xs_rank_*)",
    "relative_strength": "the stock's strength or weakness against the market (mkt_close)",
    "market_regime": "trade only when the market itself (mkt_close) is in a good state",
    "volatility": "volatility targeting, compression or expansion, calm versus stressed periods",
    "calendar": "seasonality: day of week, turn of month, month of year, holidays",
    "volume": "volume or liquidity signals, accumulation and distribution",
    "alternative_data": "trades on the sig_* signal source columns (attention, odds, filings)",
    "other": "anything that fits none of the above",
}

FIX_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string", "maxLength": 6000}},
    "required": ["code"],
    "additionalProperties": False,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{2,40}$"},
        "family": {"type": "string", "enum": list(FAMILIES)},
        "thesis": {"type": "string", "maxLength": 300},
        "code": {"type": "string", "maxLength": 6000},
    },
    "required": ["name", "family", "thesis", "code"],
    "additionalProperties": False,
}

SYSTEM = (
    "You are the strategist on a paper-trading research team. You write one daily-bar trading "
    "strategy at a time as a single Python file. Your code runs in a sandbox, is checked for "
    "lookahead bias, backtested with fees and slippage on held-out data you never see, and "
    "reviewed before anything is approved. Prefer simple, robust ideas over clever curve fits."
)


@dataclass
class Proposal:
    name: str
    thesis: str
    code: str
    cost_usd: float | None = None
    family: str = ""


def build_prompt(
    leaderboard: list[dict],
    rejections: list[dict],
    symbols: list[str],
    history: list[str] | None = None,
    family_counts: dict[str, int] | None = None,
    blocked_families: list[str] | None = None,
    signal_columns: list[str] | None = None,
    required_source: str | None = None,
) -> str:
    contract = inspect.getdoc(interface)
    tried = "\n".join(history) if history else "none yet"
    counts = family_counts or {}
    families = "\n".join(
        f"- {name}: {desc} (tried {counts.get(name, 0)} times)" for name, desc in FAMILIES.items()
    )
    blocked = ", ".join(blocked_families or []) or "none"
    extra = (
        "Extra signal columns in bars, beyond prices (use them if they fit your idea):\n"
        + "\n".join(f"- {line}" for line in signal_columns)
        + "\n\n"
        if signal_columns
        else ""
    )
    return (
        f"Write ONE new strategy.\n\nThe contract:\n{contract}\n\n"
        f"It runs on each of these symbols separately: {', '.join(symbols)}.\n"
        "To be approved it must beat buy-and-hold's Sharpe ratio on the held-out period, keep "
        "max drawdown under 20% and make at least 20 trades across all symbols.\n\n"
        "Approved strategies so far, with training-period results (best first):\n"
        f"{json.dumps(leaderboard[:5], indent=1) if leaderboard else 'none yet'}\n\n"
        "Recent rejections, with the reason. Do not repeat these mistakes:\n"
        f"{json.dumps(rejections[-8:], indent=1) if rejections else 'none yet'}\n\n"
        "Every idea tried so far (name, outcome, thesis). Do not resubmit any of these, even "
        "under a new name; a strategy whose trades match an earlier one is rejected as a "
        f"duplicate before it is tested:\n{tried}\n\n"
        f"{extra}"
        + (
            f"This round's idea MUST trade on the sig_{required_source}_* columns above; a "
            "strategy that doesn't read them is rejected before testing.\n\n"
            if required_source
            else ""
        )
        + f"Strategy families, with how often each was tried:\n{families}\n"
        f"Families used too much lately, which will be rejected without testing: {blocked}.\n"
        "Pick a family that has been tried little or never, and say which family it is.\n\n"
        + _rethink(rejections)
        + "Return a short snake_case name, the family, a two-line thesis, and the full file "
        "contents as code. "
        "Try something meaningfully different from what is already listed.\n\n"
        "Done means: the file follows the contract, runs in the sandbox, never reads a future "
        "row, trades in a way no earlier idea does, and clears the bar above on data you "
        "haven't seen. Each of these is checked by code, in that order."
    )


def _rethink(rejections: list[dict]) -> str:
    """When the last 3 ideas failed for the same reason, ask for a different premise rather
    than another variation of the same one."""
    recent = [r.get("reason") for r in rejections[-3:]]
    if len(recent) < 3 or not recent[0] or len(set(recent)) != 1:
        return ""
    return (
        f"Your last 3 ideas were all rejected for {recent[0]}. Before writing the next one, name "
        "the assumption they shared (for example, that buying dips in an uptrend still pays "
        "after costs) and drop it. Build on a different premise.\n\n"
    )


def propose(
    leaderboard: list[dict],
    rejections: list[dict],
    symbols: list[str],
    history: list[str] | None = None,
    family_counts: dict[str, int] | None = None,
    blocked_families: list[str] | None = None,
    signal_columns: list[str] | None = None,
    required_source: str | None = None,
    *,
    cost_log: str | None = "runs/agent_costs.jsonl",
    daily_cap: int | None = 40,
    model: str | None = None,
) -> Proposal:
    result = call_agent(
        build_prompt(
            leaderboard,
            rejections,
            symbols,
            history,
            family_counts,
            blocked_families,
            signal_columns,
            required_source,
        ),
        schema=SCHEMA,
        tools=[],
        system_prompt=SYSTEM,
        model=model,
        cost_log=cost_log,
        daily_cap=daily_cap,
        label="strategist",
    )
    d = result.data
    return Proposal(d["name"], d["thesis"], d["code"], result.cost_usd, d.get("family", ""))


def fix(
    name: str,
    thesis: str,
    code: str,
    error: str,
    *,
    cost_log: str | None = "runs/agent_costs.jsonl",
    daily_cap: int | None = 40,
    model: str | None = None,
) -> tuple[str, float | None]:
    """Ask the strategist to fix a code error in its own strategy, once."""
    prompt = (
        f"Your strategy {name} crashed when it ran. Fix the bug and return the whole file. "
        "Keep the same idea; change only what the error needs. Done means it runs in the "
        "sandbox and follows the contract; it will be run again to check.\n\n"
        f"Thesis: {thesis}\n\nThe contract:\n{inspect.getdoc(interface)}\n\n"
        f"The error:\n{error[-1500:]}\n\nThe code:\n{code}"
    )
    result = call_agent(
        prompt,
        schema=FIX_SCHEMA,
        tools=[],
        system_prompt=SYSTEM,
        model=model,
        cost_log=cost_log,
        daily_cap=daily_cap,
        label="strategist_fix",
    )
    return result.data["code"], result.cost_usd
