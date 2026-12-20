"""Run rounds of the agent team.

uv run python run_round.py --rounds 10            # real agents, Alpaca data
uv run python run_round.py --dry-run --synthetic  # no agents, no network: checks the pipeline
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from agentcall import AgentCallError, DailyCapExceeded

from trading import pipeline
from trading.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe

README = Path("README.md")
START, END = "<!-- results:start -->", "<!-- results:end -->"


def dry_run_agents():
    """Stand-ins for the two agents so the whole loop can run with no Claude calls."""
    from reviewbot import Verdict

    from trading.strategist.agent import Proposal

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


def make_agents(dry_run: bool, daily_cap: int, model: str | None):
    """Return (propose, review, fix): the real agents, or stand-ins that make no Claude calls."""
    if dry_run:
        return (*dry_run_agents(), None)
    from trading.reviewer import review_candidate
    from trading.strategist.agent import fix as real_fix
    from trading.strategist.agent import propose as real_propose

    def propose(lb, rej, syms, **context):
        return real_propose(lb, rej, syms, **context, daily_cap=daily_cap, model=model)

    def review(code, report):
        return review_candidate(code, report, daily_cap=daily_cap, model=model)

    def fix(name, thesis, code, error):
        return real_fix(name, thesis, code, error, daily_cap=daily_cap, model=model)

    return propose, review, fix


def run_rounds(
    bars,
    rounds: int,
    *,
    propose,
    review,
    paths: pipeline.Paths,
    fix=None,
    stop_at_live=None,
    require_sources: list[str] | None = None,
) -> list:
    """Run up to `rounds` rounds, stopping early if the daily cap is reached, or once
    `stop_at_live` strategies are approved and live."""
    records = []
    for i in range(1, rounds + 1):
        if stop_at_live and len(list(paths.approved.glob("*.py"))) >= stop_at_live:
            print(f"Stopping: {stop_at_live} strategies are live, the roster is full.")
            break
        try:
            source = require_sources[(i - 1) % len(require_sources)] if require_sources else None
            record = pipeline.run_round(
                bars, propose=propose, review=review, paths=paths, fix=fix, required_source=source
            )
        except DailyCapExceeded as exc:
            print(f"Stopping: {exc}")
            break
        except AgentCallError as exc:
            print(f"Round {i}: agent call failed, skipping. {exc}")
            continue
        verdict = "APPROVED" if record.approved else f"rejected at {record.stage}: {record.reason}"
        using = f" [{record.source}]" if record.source else ""
        print(f"Round {i}{using}: {record.name} -> {verdict}")
        records.append(record)
    return records


def update_readme(markdown: str, start: str = START, end: str = END) -> None:
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    if start in text and end in text:
        new = re.sub(f"{start}.*?{end}", lambda _: f"{start}\n{markdown}\n{end}", text, flags=re.S)
        README.write_text(new, encoding="utf-8")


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

    paths = pipeline.Paths(Path(args.root))
    propose, review, fix = make_agents(args.dry_run, args.daily_cap, args.model)
    run_rounds(bars, args.rounds, propose=propose, review=review, paths=paths, fix=fix)

    table = pipeline.results_markdown(paths)
    print("\n" + table)
    if args.update_readme:
        update_readme(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
