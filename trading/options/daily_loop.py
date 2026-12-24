"""The options desk's daily loop, on GitHub Actions after the market closes.

uv run python -m trading.options.daily_loop --synthetic --dry-run   # made-up data, fake agents
uv run python -m trading.options.daily_loop                         # real prices and agents

1. Top up the price history (stock minutes, listed contracts, implied volatility).
2. New AI rounds: the strategist writes options strategies, tested on real option prices.
3. Recheck every approved strategy, keep the best 8, and update each one's money.
4. Write what the trading program (fast_loop.py) needs: who trades, with how much.

It never sends orders. Trading happens in fast_loop.py, on its own machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from trading.core import alpaca_paper, pipeline, rounds
from trading.core.daily import live_markdown, recheck_and_fund
from trading.core.history import build_history
from trading.core.paths import Paths, append_jsonl
from trading.core.roster import ROSTER_CAP
from trading.options.desk import DESK
from trading.options.reviewer import INSTRUCTIONS, REASONS
from trading.options.strategist import BRIEF

PAPER_START = 100_000.0  # what a new Alpaca paper account holds
README_MARKS = ("<!-- options-results:start -->", "<!-- options-results:end -->")
LIVE_MARKS = ("<!-- options-live:start -->", "<!-- options-live:end -->")
BASELINES = Path(__file__).parent / "strategies/baselines"


def dry_run_agents():
    """Stand-ins for the agents, so the loop can run with no Claude calls."""
    from reviewbot import Verdict

    from trading.core.strategist import Proposal

    peeker = (
        'STRUCTURE = "long_put"\nDAYS_TO_EXPIRY = 7\n\n\ndef generate_signals(bars):\n'
        "    day = bars.index.normalize()\n"
        "    last = bars['close'].groupby(day).transform('last')\n"
        "    return (last > bars['day_open']).astype(float)\n"
    )
    ideas = [
        (
            "dry_morning",
            "intraday_momentum",
            (BASELINES / "morning_strength.py").read_text("utf-8"),
        ),
        ("dry_peeker", "other", peeker),
        ("dry_condor", "sell_premium", (BASELINES / "calm_condor.py").read_text("utf-8")),
    ]
    count = {"n": 0}

    def propose(leaderboard, rejections, symbols, **context):
        name, family, code = ideas[count["n"] % len(ideas)]
        count["n"] += 1
        return Proposal(name, f"dry run: {name}", code, 0.0, family)

    def review(code, report):
        return Verdict(approved=True, reason=None, notes="dry run: auto-approved")

    return propose, review, None


def make_agents(dry_run: bool, daily_cap: int, model: str | None, paths: Paths):
    if dry_run:
        return dry_run_agents()
    return rounds.make_agents(
        BRIEF, REASONS, INSTRUCTIONS, cost_log=paths.agent_costs, daily_cap=daily_cap, model=model
    )


def load_data(synthetic: bool):
    if synthetic:
        from trading.options.engine.synthetic import synthetic_market

        return synthetic_market()
    from trading.options.engine.alpaca_data import AlpacaData
    from trading.options.engine.market import load_market

    # Prices need any Alpaca key. Until the options account exists, the stock desk's works.
    found = alpaca_paper.keys("options") or alpaca_paper.require_keys("stocks")
    client = AlpacaData(*found)
    market = load_market(client)
    print(f"Prices: {len(market.days())} days, {market.days()[-1]:%Y-%m-%d} the newest")
    return market


def account(synthetic: bool, paths: Paths, now: datetime) -> float:
    """The options account's value, logged each run. A made-up $100,000 until it exists."""
    if synthetic or not alpaca_paper.keys("options"):
        return PAPER_START
    client = alpaca_paper.paper_client("options")
    snap = alpaca_paper.account_snapshot(client)
    paths.site.mkdir(parents=True, exist_ok=True)
    (paths.site / "account.json").write_text(json.dumps(snap, indent=1) + "\n", encoding="utf-8")
    append_jsonl(
        paths.equity_log,
        {
            "ts": now.isoformat(timespec="seconds"),
            "equity": snap["equity"],
            "positions": len(snap["positions"]),
        },
    )
    return snap["equity"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ai-rounds", type=int, default=3, help="new AI rounds (default 3)")
    parser.add_argument(
        "--max-minutes", type=float, default=110, help="start no new round after this long"
    )
    parser.add_argument("--daily-cap", type=int, default=40, help="max agent calls per day")
    parser.add_argument("--model", default=None)
    parser.add_argument("--synthetic", action="store_true", help="made-up prices, no Alpaca")
    parser.add_argument("--dry-run", action="store_true", help="fake agents, no Claude calls")
    parser.add_argument("--roster-cap", type=int, default=ROSTER_CAP)
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    now = datetime.now(UTC)
    paths = Paths(Path(args.root), desk="options")
    market = load_data(args.synthetic)

    print("== 1. New strategies ==")
    if args.ai_rounds > 0:
        ready, why = (True, "") if args.dry_run else rounds.claude_ready()
        if ready:
            propose, review, fix = make_agents(args.dry_run, args.daily_cap, args.model, paths)
            improve = (
                (lambda name, thesis, code, results: (code, 0.0))
                if args.dry_run
                else rounds.make_improver(
                    BRIEF, cost_log=paths.agent_costs, daily_cap=args.daily_cap, model=args.model
                )
            )
            rounds.run_rounds(
                DESK,
                market,
                args.ai_rounds,
                propose=propose,
                review=review,
                paths=paths,
                fix=fix,
                improve=improve,
                max_minutes=args.max_minutes,
            )
        else:
            rounds.warn(f"Skipping AI rounds: {why}. The recheck still runs.")

    checks, roster, ledger = recheck_and_fund(
        DESK,
        market,
        paths,
        equity=account(args.synthetic, paths, now),
        roster_cap=args.roster_cap,
        now=now,
    )
    write_volatility(market, paths)
    data = build_history(
        DESK, market, checks, roster, ledger, paths, roster_cap=args.roster_cap, now=now
    )
    print(f"\nDashboard data: {len(data['strategies'])} strategies written to {paths.site}")
    if args.update_readme:
        rounds.update_readme(pipeline.results_markdown(paths), *README_MARKS)
        rounds.update_readme(live_markdown(ledger, roster, checks, paths, now), *LIVE_MARKS)
    return 0


def write_volatility(market, paths: Paths) -> None:
    """The last year of implied volatility per stock, which the trading program reads."""
    recent = market.iv.tail(260).round(4)
    paths.runs.mkdir(parents=True, exist_ok=True)
    recent.to_csv(paths.runs / "iv.csv")


if __name__ == "__main__":
    sys.exit(main())
