"""Run rounds of the stock desk's agent team.

uv run python -m trading.stocks.run_round --rounds 10            # real agents and prices
uv run python -m trading.stocks.run_round --dry-run --synthetic  # fake ones, no network
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from agentcall import AgentCallError

from trading.core import pipeline, rounds
from trading.core.paths import Paths, read_jsonl
from trading.stocks import wild
from trading.stocks.desk import DESK
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe
from trading.stocks.evolving import Evolver
from trading.stocks.reviewer import INSTRUCTIONS, REASONS
from trading.stocks.strategist import BRIEF

START, END = "<!-- results:start -->", "<!-- results:end -->"


def dry_run_agents():
    """Stand-ins for the two agents so the whole loop can run with no Claude calls."""
    from reviewbot import Verdict

    from trading.core.strategist import Proposal

    ideas = [
        (
            "dry_ma_cross",
            "Trend: 20-day average above 50-day.",
            "import pandas as pd\n\ndef generate_signals(bars):\n"
            "    fast = bars['close'].rolling(20).mean()\n"
            "    slow = bars['close'].rolling(50).mean()\n"
            "    return (fast > slow).astype(float)\n",
        ),
        (
            "dry_peeker",
            "Cheats by reading tomorrow's close.",
            "import pandas as pd\n\ndef generate_signals(bars):\n"
            "    return (bars['close'].shift(-1) > bars['close']).astype(float)\n",
        ),
        (
            "dry_file_reader",
            "Tries to read a file.",
            "import os\n\ndef generate_signals(bars):\n    return bars['close'] * 0\n",
        ),
    ]
    count = {"n": 0}

    def propose(leaderboard, rejections, symbols, **context):
        name, thesis, code = ideas[count["n"] % len(ideas)]
        count["n"] += 1
        return Proposal(name, thesis, code, 0.0)

    def review(code, report):
        return Verdict(approved=True, reason=None, notes="dry run: auto-approved")

    return propose, review


def make_agents(
    dry_run: bool, daily_cap: int, model: str | None, paths: Paths | None = None, bars=None
):
    """(propose, review, fix): the real agents, or stand-ins that make no Claude calls. With
    `bars`, half of the ideas evolve from the best ones and half are brand new and wild."""
    if dry_run:
        return (*dry_run_agents(), None)
    paths = paths or Paths()
    calls = {"cost_log": paths.agent_costs, "daily_cap": daily_cap, "model": model}
    propose, review, fix = rounds.make_agents(BRIEF, REASONS, INSTRUCTIONS, **calls)
    if bars is not None:
        propose = half_and_half(propose, bars, paths, {**calls, "cost_log": str(paths.agent_costs)})
    return propose, review, fix


def half_and_half(plain, bars, paths: Paths, calls: dict):
    """A strategist that takes turns: a brand new idea, then one made from the best so far."""
    evolver = Evolver(bars, paths)

    def propose(leaderboard, rejections, symbols, **context):
        if context.get("required_source"):  # asked for by hand: a plain idea on that source
            return plain(leaderboard, rejections, symbols, **context)
        idea = None
        if pipeline.evolve_next(paths):
            try:
                idea = evolver.propose(**calls)
            except AgentCallError:  # the caller handles these, the daily limit included
                raise
            except Exception as exc:  # orders still have to go out tonight
                rounds.warn(f"Couldn't evolve an idea, writing a new one instead: {exc!r}")
        rng = random.Random(len(read_jsonl(paths.rounds)))  # new starting points each time
        return idea or wild.propose(rejections, symbols, rng=rng, context=context, **calls)

    return propose


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--daily-cap",
        type=int,
        default=40,
        help="max agent calls per day across all runs (default 40)",
    )
    parser.add_argument("--model", default=None, help="Claude model for both agents")
    parser.add_argument("--dry-run", action="store_true", help="fake agents, no Claude calls")
    parser.add_argument("--synthetic", action="store_true", help="made-up bars, no Alpaca")
    parser.add_argument("--refresh-data", action="store_true", help="re-download bars")
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument(
        "--update-readme", action="store_true", help="write the results table into README.md"
    )
    parser.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.synthetic:
        bars = synthetic_universe()
    else:
        bars = load_bars(args.symbols.split(","), refresh=args.refresh_data)

    paths = Paths(Path(args.root))
    propose, review, fix = make_agents(args.dry_run, args.daily_cap, args.model, paths, bars)
    rounds.run_rounds(DESK, bars, args.rounds, propose=propose, review=review, paths=paths, fix=fix)

    table = pipeline.results_markdown(paths)
    print("\n" + table)
    if args.update_readme:
        rounds.update_readme(table, START, END)
    return 0


if __name__ == "__main__":
    sys.exit(main())
