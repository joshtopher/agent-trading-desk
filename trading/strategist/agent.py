"""The strategist agent: writes one new strategy file per round."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass

from agentcall import call_agent

from trading.strategies import interface

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{2,40}$"},
        "thesis": {"type": "string", "maxLength": 300},
        "code": {"type": "string", "maxLength": 6000},
    },
    "required": ["name", "thesis", "code"],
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


def build_prompt(
    leaderboard: list[dict],
    rejections: list[dict],
    symbols: list[str],
    history: list[str] | None = None,
) -> str:
    contract = inspect.getdoc(interface)
    tried = "\n".join(history) if history else "none yet"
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
        "Return a short snake_case name, a two-line thesis, and the full file contents as code. "
        "Try something meaningfully different from what is already listed."
    )


def propose(
    leaderboard: list[dict],
    rejections: list[dict],
    symbols: list[str],
    history: list[str] | None = None,
    *,
    cost_log: str | None = "runs/agent_costs.jsonl",
    daily_cap: int | None = 40,
    model: str | None = None,
) -> Proposal:
    result = call_agent(
        build_prompt(leaderboard, rejections, symbols, history),
        schema=SCHEMA,
        tools=[],
        system_prompt=SYSTEM,
        model=model,
        cost_log=cost_log,
        daily_cap=daily_cap,
        label="strategist",
    )
    d = result.data
    return Proposal(d["name"], d["thesis"], d["code"], result.cost_usd)
