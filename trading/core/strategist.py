"""The strategist agent: writes one new strategy file per round. A desk gives it a Brief: what
kind of strategy to write, the contract its code must follow, and the bar it must clear."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory

from agentcall import call_agent

FIX_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string", "maxLength": 6000}},
    "required": ["code"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Brief:
    system: str  # who the agent is
    contract: str  # what the strategy file must define
    families: dict[str, str]  # kinds of strategy, with what each one bets on
    bar: str  # what it takes to be approved
    max_code: int = 6000

    @property
    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{2,40}$"},
                "family": {"type": "string", "enum": list(self.families)},
                "thesis": {"type": "string", "maxLength": 300},
                "code": {"type": "string", "maxLength": self.max_code},
            },
            "required": ["name", "family", "thesis", "code"],
            "additionalProperties": False,
        }


@dataclass
class Proposal:
    name: str
    thesis: str
    code: str
    cost_usd: float | None = None
    family: str = ""
    how: str = ""  # "new" or "evolved", on a desk that does both
    parents: list[str] = field(default_factory=list)  # the ideas it was made from
    change: str = ""  # what was changed in them
    wish: str = ""  # data the strategist would like to have


def build_prompt(
    brief: Brief,
    leaderboard: list[dict],
    rejections: list[dict],
    symbols: list[str],
    history: list[str] | None = None,
    family_counts: dict[str, int] | None = None,
    blocked_families: list[str] | None = None,
    signal_columns: list[str] | None = None,
    required_source: str | None = None,
    required_kind: str | None = None,
) -> str:
    tried = "\n".join(history) if history else "none yet"
    counts = family_counts or {}
    families = "\n".join(
        f"- {name}: {desc} (tried {counts.get(name, 0)} times)"
        for name, desc in brief.families.items()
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
        f"Write ONE new strategy.\n\nThe contract:\n{brief.contract}\n\n"
        f"It runs on each of these symbols separately: {', '.join(symbols)}.\n"
        f"{brief.bar}\n\n"
        "Approved strategies so far, with training-period results (best first):\n"
        f"{json.dumps(leaderboard[:5], indent=1) if leaderboard else 'none yet'}\n\n"
        "Recent rejections, with the reason. Do not repeat these mistakes. The final test runs on "
        "months you never see, and you're only told whether an idea passed it, so that new ideas "
        "aren't tuned to those months. Training-period results are shown instead:\n"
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
        + (
            f"This round's idea MUST be a {required_kind}: each round is given a different kind, "
            "so that the ideas differ. Start from what makes that kind pay, then find the moments "
            "when it should.\n\n"
            if required_kind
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


def _call(prompt: str, **options):
    """Ask the strategist, with no tools and from an empty folder, so the prompt is all it sees:
    the repo it would otherwise start in holds every idea's scores."""
    with TemporaryDirectory() as empty:
        return call_agent(prompt, tools=[], cwd=empty, **options)


def propose(
    brief: Brief,
    leaderboard: list[dict],
    rejections: list[dict],
    symbols: list[str],
    *,
    cost_log: str | None,
    daily_cap: int | None = 40,
    model: str | None = None,
    **context,
) -> Proposal:
    result = _call(
        build_prompt(brief, leaderboard, rejections, symbols, **context),
        schema=brief.schema,
        system_prompt=brief.system,
        model=model,
        cost_log=cost_log,
        daily_cap=daily_cap,
        label="strategist",
    )
    d = result.data
    return Proposal(d["name"], d["thesis"], d["code"], result.cost_usd, d.get("family", ""))


def improve(
    brief: Brief,
    name: str,
    thesis: str,
    code: str,
    results: str,
    *,
    cost_log: str | None,
    daily_cap: int | None = 40,
    model: str | None = None,
) -> tuple[str, float | None]:
    """Ask the strategist to rework its own idea, given how it did on the training period."""
    prompt = (
        f"Your strategy {name} ran on the training period. Improve it and return the whole file. "
        "Work out from the results what hurts it most, and change that: when it enters, how long "
        "it holds, or when it gives up. Keep the thesis and the kind of position. Prefer removing "
        "a rule to adding one, and round numbers to tuned ones: next comes one final test on "
        "months you never see, and rules that only fit the training period fail it.\n\n"
        f"Thesis: {thesis}\n\nThe contract:\n{brief.contract}\n\n{brief.bar}\n\n"
        f"Training results:\n{results}\n\nThe code:\n{code}"
    )
    result = _call(
        prompt,
        schema=FIX_SCHEMA,
        system_prompt=brief.system,
        model=model,
        cost_log=cost_log,
        daily_cap=daily_cap,
        label="strategist_improve",
    )
    return result.data["code"], result.cost_usd


def fix(
    brief: Brief,
    name: str,
    thesis: str,
    code: str,
    error: str,
    *,
    cost_log: str | None,
    daily_cap: int | None = 40,
    model: str | None = None,
) -> tuple[str, float | None]:
    """Ask the strategist to fix a code error in its own strategy, once."""
    prompt = (
        f"Your strategy {name} crashed when it ran. Fix the bug and return the whole file. "
        "Keep the same idea; change only what the error needs. Done means it runs in the "
        "sandbox and follows the contract; it will be run again to check.\n\n"
        f"Thesis: {thesis}\n\nThe contract:\n{brief.contract}\n\n"
        f"The error:\n{error[-1500:]}\n\nThe code:\n{code}"
    )
    result = _call(
        prompt,
        schema=FIX_SCHEMA,
        system_prompt=brief.system,
        model=model,
        cost_log=cost_log,
        daily_cap=daily_cap,
        label="strategist_fix",
    )
    return result.data["code"], result.cost_usd
