"""The other half of the search: brand new ideas nobody would think to try.

Asked plainly for a new idea, Claude writes the ones in every trading book. So this brief bans
those, draws random starting points from outside finance, and has Claude list several ideas and
throw the obvious ones away before it writes one. Its ideas pass the same tests as any other."""

from __future__ import annotations

import dataclasses
import json
import random

from trading.core.pipeline import EARLY_STAGES
from trading.core.strategist import Brief, Proposal, _call
from trading.stocks.strategist import BRIEF

FAMILY = "wild"
FAMILIES = {FAMILY: "an idea that has no name in any trading book"}
DRAFTS = 8  # one-line ideas it lists before picking one
STARTS = 3  # random starting points per idea

WILD_BRIEF = dataclasses.replace(
    BRIEF,
    system=(
        "You are the oddball on a paper-trading research team. The others have already tried "
        "everything in the books. You're here for the ideas nobody would ever think to test. You "
        "write one daily-bar trading strategy at a time as a single Python file. It runs in a "
        "sandbox, is checked for lookahead bias and tested with costs on data you never see. The "
        "money is fake: an idea that fails costs nothing, and a dull one wastes the round. Be "
        "wild in the idea and plain in the code: few rules, few numbers, nothing tuned."
    ),
    families=FAMILIES,
)

# Ideas with a name. Each is a costume Claude likes to dress a new idea in.
KNOWN = (
    "moving averages and trend filters (including 'only above the 200-day average')",
    "RSI, Bollinger bands, stochastics, z-scores and any other 'it fell too far, buy the bounce'",
    "breakouts, new highs, channels, squeezes, gaps, candle patterns, support and resistance",
    "momentum of every kind: own, relative, residual, overnight, 12-1, smooth path, seasonal",
    "low volatility, low beta, volatility targeting, calm or bull market filters",
    "lottery stocks, disposition effect, 52-week high, short-term reversal, pairs, lead and lag "
    "against the index",
    "volume spikes, on-balance volume, accumulation, turnover premium",
    "turn of the month, day of the week, holidays, 'sell in May', options expiry, earnings dates",
    "attention spikes, copying insiders or politicians, trading before or after the Fed",
)

# Things that have nothing to do with trading. Three are drawn for each idea.
SPARKS = (
    "a predator that only hunts when the herd stops moving",
    "how a crowd leaves a stadium",
    "a dripping tap whose rhythm goes from regular to chaotic",
    "tree rings: narrow years, wide years, and what the last ones say",
    "the way ice cracks quietly before it breaks",
    "a bored child on a long car ride",
    "a thermostat that overshoots",
    "birdsong that changes when a hawk is near",
    "handwriting: the same person, on a good day and a bad day",
    "a queue where people join because others are in it",
    "the immune system remembering an old infection",
    "a comedian's timing: the pause before the punchline",
    "tides, and what they leave on the beach",
    "someone humming the same tune without noticing",
    "compressing a file: boring data shrinks, surprising data doesn't",
    "a card counter who bets on what must still be in the deck",
    "a rumor going round a school",
    "gears that slip after too many turns",
    "a river changing its bed after a flood",
    "a chess player who is out of time",
    "sleep debt",
    "a metronome on a wobbling table, and two of them falling into step",
    "earthquake aftershocks and how fast they die out",
    "a waiter who remembers only unpaid orders",
    "mold growing where nobody looks",
    "a dog that didn't bark",
    "a boxer who drops the left hand before every right",
    "an auction where nobody wants to bid first",
    "a language losing its rare words",
    "traffic jams that move backward with no accident ahead",
    "a photograph developing slowly",
    "a poker player whose bets are always the same size, until one isn't",
    "bees choosing a new home",
    "a clock that is wrong in the same way every day",
    "wear on a staircase",
    "the last guest at a party",
    "a spelling mistake copied from book to book",
    "a rubber band stretched twice",
    "a lighthouse seen from a moving ship",
    "yesterday's newspaper",
    "a magician's other hand",
    "the smell of rain before rain",
    "a ladder with one missing rung",
    "a game of telephone",
    "a wound healing from the edges in",
    "an echo that comes back louder than the shout",
    "someone counting to ten to stay calm",
    "a tide of tourists and the town after they leave",
)

# Ways to look at the same data that nobody bothers with.
ANGLES = (
    "the order in which things happened, and never how big they were",
    "what stopped happening",
    "how predictable the stock has become, whichever way it goes",
    "when during the past weeks its surprises came, and how evenly they were spread",
    "how the stock's own habits today differ from its habits a year ago",
    "two columns that have nothing to do with each other",
    "the days nobody would look at twice",
    "how the stock behaves on the market's strangest days",
    "a count of rare events, as a clock",
    "the shape of the day (open, high, low, close) as a kind of alphabet",
    "how often the stock disagrees with its rank among the others",
    "what the crowd reads about against what the crowd trades",
)


def schema(brief: Brief = WILD_BRIEF) -> dict:
    return {
        "type": "object",
        "properties": {
            "drafts": {
                "type": "array",
                "items": {"type": "string", "maxLength": 200},
                "minItems": DRAFTS,
                "maxItems": DRAFTS,
            },
            "why_new": {"type": "string", "maxLength": 300},
            "name": brief.schema["properties"]["name"],
            "thesis": {"type": "string", "maxLength": 300},
            "wish": {"type": "string", "maxLength": 200},
            "code": {"type": "string", "maxLength": brief.max_code},
        },
        "required": ["drafts", "why_new", "name", "thesis", "wish", "code"],
        "additionalProperties": False,
    }


def build_prompt(
    rejections: list[dict],
    symbols: list[str],
    *,
    history: list[str] | None = None,
    signal_columns: list[str] | None = None,
    rng: random.Random | None = None,
    **_ignored,  # the best ideas so far and the family counts would only pull it back to them
) -> str:
    rng = rng or random.Random()
    starts = [*rng.sample(SPARKS, STARTS - 1), rng.choice(ANGLES)]
    mistakes = [r for r in rejections if r.get("stage") in EARLY_STAGES][-5:]
    listed = "\n".join(f"- {x}" for x in KNOWN)
    return (
        "Invent ONE trading strategy that nobody has ever thought to try.\n\n"
        "Random starting points for this one. Use one, or crash two together:\n"
        + "\n".join(f"- {s}" for s in starts)
        + "\n\nHow to get there:\n"
        f"1. List {DRAFTS} different one-line ideas in drafts. The first few will be ordinary, "
        "because everyone's are. Make each one stranger than the one before.\n"
        "2. Throw out every draft that has a name, that a trading book, paper or forum already "
        "has, or that is close to an idea listed below.\n"
        "3. Strip away the metaphor from what's left. If the bare rule is 'buy what fell', 'buy "
        "what rose', 'hold when it's calm' or 'trade on certain dates', it's an old idea in a "
        "costume. Throw it out too.\n"
        "4. Pick the strangest survivor that these columns can really test, and write it. In "
        "why_new, say what makes it unlike anything listed below.\n\n"
        "It still needs a reason: something real that people, companies or computers do that "
        "could make it pay, however far-fetched. A reviewer turns down pure number magic. In the "
        "thesis, say what it buys, when, and why, in plain words that someone who has never "
        "traded can picture.\n\n"
        "Already taken, all of it, also as a filter on top of something else:\n"
        f"{listed}\n\n"
        "Already tried here (name, outcome, thesis). Stay far away from all of these; one that "
        "trades like any of them is rejected as a copy before it's tested:\n"
        + ("\n".join(history) if history else "none yet")
        + f"\n\nThe contract:\n{WILD_BRIEF.contract}\n\n"
        f"It runs on each of these symbols separately: {', '.join(symbols)}. Your code isn't told "
        "which one it's looking at. Prices are adjusted for splits and dividends, so round "
        "numbers and price digits mean nothing.\n"
        + (
            "Extra columns in bars, beyond prices. Missing before their first day, so treat NaN "
            "as 'don't know':\n" + "\n".join(f"- {line}" for line in signal_columns) + "\n"
            if signal_columns
            else ""
        )
        + f"\n{WILD_BRIEF.bar} It must also trade in most years, on many of the stocks. Costs are "
        "paid on every change of position, so hold for days or weeks.\n\n"
        + (
            "Recent code mistakes to avoid:\n" + json.dumps(mistakes, indent=1) + "\n\n"
            if mistakes
            else ""
        )
        + "In wish, name one kind of data you don't have here that would make your strangest "
        "ideas testable. Don't use it in the code.\n\n"
        "Return the drafts, why_new, a short snake_case name, a two-line thesis, the wish, and the "
        "full file as code. The code runs in the sandbox, never reads a future row, and uses at "
        "most 5 numbers you chose."
    )


def propose(rejections, symbols, *, rng: random.Random | None = None, context=None, **calls):
    result = _call(
        build_prompt(rejections, symbols, rng=rng, **(context or {})),
        schema=schema(),
        system_prompt=WILD_BRIEF.system,
        label="strategist_wild",
        **calls,
    )
    d = result.data
    return Proposal(
        d["name"], d["thesis"], d["code"], result.cost_usd, FAMILY, how="new", wish=d["wish"]
    )
