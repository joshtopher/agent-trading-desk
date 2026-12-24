"""The strategist agent, asked to breed: change one kept idea, or combine two.

It sees the parents' code and how they did in each practice year. It's never told anything about
the check year or the exam, not even whether an idea passed."""

from __future__ import annotations

from dataclasses import dataclass

from trading.core import practice
from trading.core.strategist import Brief, _call

MAX_NUMBERS = 5

# What it takes to be kept, in the practice years. Both sides of the trial are told this.
PRACTICE_BAR = (
    "It's scored on the practice years. For each year, take its Sharpe ratio minus that of buying "
    "every stock once and keeping it. The score is the average over the years, minus half the "
    "spread between them, so it has to work year after year. It must also gain at least "
    f"{practice.MIN_GAIN_A_YEAR:.0%} a year after costs on the whole account, make at least "
    f"{practice.MIN_TRADES_A_YEAR} trades a year across all symbols, never fall "
    f"{practice.MAX_DRAWDOWN:.0%} from a high, and still make money if trading costs double."
)
RULES = (
    "Prefer removing a rule to adding one, and round numbers to tuned ones. Use at most "
    f"{MAX_NUMBERS} tunable numbers (window lengths, thresholds, holding days). It will be tested "
    "on later years you never see, and rules that only fit the practice years fail there."
)


@dataclass
class Bred:
    name: str
    thesis: str
    change: str
    code: str
    cost_usd: float | None = None


def _schema(brief: Brief) -> dict:
    return {
        "type": "object",
        "properties": {
            "name": brief.schema["properties"]["name"],
            "thesis": {"type": "string", "maxLength": 300},
            "change": {"type": "string", "maxLength": 160},
            "code": {"type": "string", "maxLength": brief.max_code},
        },
        "required": ["name", "thesis", "change", "code"],
        "additionalProperties": False,
    }


def describe(name: str, code: str, result: dict) -> str:
    """One parent, with its practice results."""
    years = "\n".join(
        f"- {y['year']}: gained {y['gain']:.1%}, Sharpe {y['sharpe']:.2f} against buy and hold's "
        f"{y['hold_sharpe']:.2f}, {y['trades']} trades"
        for y in result["years"]
    )
    broken = "; ".join(result["broken"]) or "none"
    return (
        f"Strategy {name}, score {result['score']:.2f}.\n{years}\n"
        f"Rules it breaks: {broken}.\nIts code:\n{code}\n"
    )


def change_prompt(brief: Brief, parent: str, failed: list[str]) -> str:
    tried = "\n".join(f"- {f}" for f in failed[-10:]) or "- none yet"
    return (
        "Improve this strategy. Find its biggest weakness in the results below, and make one "
        f"change that fixes it. {RULES}\n\n{parent}\n"
        f"Changes already tried on it that didn't help:\n{tried}\n\n"
        f"The contract:\n{brief.contract}\n\n{brief.bar}\n\n"
        "Return a new short snake_case name, a two-line thesis, what you changed in one short "
        "sentence, and the full file as code."
    )


def combine_prompt(brief: Brief, first: str, second: str) -> str:
    return (
        "Combine these two strategies into one. Take what makes each of them work and build a "
        "single simple idea from it, instead of joining all their rules together. "
        f"{RULES}\n\nFirst:\n{first}\nSecond:\n{second}\n"
        f"The contract:\n{brief.contract}\n\n{brief.bar}\n\n"
        "Return a new short snake_case name, a two-line thesis, what you took from each in one "
        "short sentence, and the full file as code."
    )


def breed(brief: Brief, prompt: str, label: str, **options) -> Bred:
    result = _call(
        prompt, schema=_schema(brief), system_prompt=brief.system, label=label, **options
    )
    d = result.data
    return Bred(d["name"], d["thesis"], d["change"], d["code"], result.cost_usd)
