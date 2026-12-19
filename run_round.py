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

    def propose(leaderboard, rejections, symbols):
        name, thesis, code = ideas[count["n"] % len(ideas)]
        count["n"] += 1
        return Proposal(name, thesis, code, 0.0)

    def review(code, report):
        return Verdict(approved=True, reason=None, notes="dry run: auto-approved")

    return propose, review


def update_readme(markdown: str) -> None:
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    if START in text and END in text:
        new = re.sub(f"{START}.*?{END}", f"{START}\n{markdown}\n{END}", text, flags=re.S)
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
    if args.dry_run:
        propose, review = dry_run_agents()
    else:
        from trading.reviewer import review_candidate
        from trading.strategist.agent import propose as real_propose

        def propose(lb, rej, syms):
            return real_propose(lb, rej, syms, daily_cap=args.daily_cap, model=args.model)

        def review(code, report):
            return review_candidate(code, report, daily_cap=args.daily_cap, model=args.model)

    for i in range(1, args.rounds + 1):
        try:
            record = pipeline.run_round(bars, propose=propose, review=review, paths=paths)
        except DailyCapExceeded as exc:
            print(f"Stopping: {exc}")
            break
        except AgentCallError as exc:
            print(f"Round {i}: agent call failed, skipping. {exc}")
            continue
        verdict = "APPROVED" if record.approved else f"rejected at {record.stage}: {record.reason}"
        print(f"Round {i}: {record.name} -> {verdict}")

    table = pipeline.results_markdown(paths)
    print("\n" + table)
    if args.update_readme:
        update_readme(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
