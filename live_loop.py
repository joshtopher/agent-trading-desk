"""Version 3: the daily live loop. GitHub Actions runs it every weekday after the US close.

uv run python live_loop.py --synthetic --dry-run   # made-up data, fake agents, no orders
uv run python live_loop.py                         # real data; AI rounds if Claude is set up;
                                                   # plans orders but sends nothing
uv run python live_loop.py --submit                # also sends the orders to the PAPER account

Steps, in order:
1. New AI rounds (a few a day, under the daily cap).
2. Recheck every live and benched strategy on the newest data; retire the ones that keep
   failing, and keep at most --roster-cap strategies live (the weakest go to the bench).
3. Allocate the money across the live strategies; new ones start on probation.
4. Plan orders to those weights under the risk limits and kill switch, and send them only
   with --submit.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import plan_orders
import run_round
from trading import pipeline
from trading.engine.backtest import daily_returns
from trading.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe
from trading.live.allocator import allocate
from trading.live.recheck import load_state, recheck
from trading.live.roster import ROSTER_CAP, Roster, update_roster

LIVE_START, LIVE_END = "<!-- live:start -->", "<!-- live:end -->"
IN_ACTIONS = os.getenv("GITHUB_ACTIONS") == "true"


def warn(message: str) -> None:
    """Print a message, and show it as a warning on the GitHub Actions run page."""
    print(f"::warning::{message}" if IN_ACTIONS else f"Note: {message}")


def have_alpaca_keys() -> bool:
    from dotenv import load_dotenv

    load_dotenv()
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))


def claude_ready() -> tuple[bool, str]:
    """AI rounds need the claude CLI, and in GitHub Actions the sign-in token secret."""
    if IN_ACTIONS and not os.getenv("CLAUDE_CODE_OAUTH_TOKEN"):
        return False, "add the CLAUDE_CODE_OAUTH_TOKEN secret (from `claude setup-token`)"
    if not shutil.which("claude"):
        return False, "the claude CLI isn't installed"
    return True, ""


def live_markdown(checks, allocation, roster: Roster, paths: pipeline.Paths, now: datetime) -> str:
    state = load_state(paths)
    lines = [f"Last run: {now:%Y-%m-%d %H:%M} UTC."]
    equity_log = paths.root / plan_orders.EQUITY_LOG
    if equity_log.exists():
        rows = [json.loads(x) for x in equity_log.read_text(encoding="utf-8").splitlines() if x]
        if rows:
            first, last = rows[0]["equity"], rows[-1]["equity"]
            change = last / first - 1 if first else 0.0
            lines.append(
                f"Paper account: ${last:,.2f} ({change:+.1%} since the first live day, "
                f"{len(rows)} days logged)."
            )
    lines += [
        "",
        f"Roster: {len(roster.live)} live, {len(roster.bench)} on the bench.",
        "",
        "| Strategy | Status | Weight | Recent Sharpe | Held-out Sharpe today | Misses in a row |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    live = [c for c in checks if not c.retired and c.status == "live"]
    for c in sorted(live, key=lambda c: -allocation.weights.get(c.name, 0.0)):
        detail = allocation.details.get(c.name, {})
        sharpe = c.holdout.get("sharpe")
        status = (
            f"probation until {roster.probation[c.name]}" if c.name in roster.probation else "live"
        )
        lines.append(
            f"| {c.name} | {status} | {allocation.weights.get(c.name, 0.0):.0%} | "
            f"{detail.get('recent_sharpe', 0.0):.2f} | "
            f"{'' if sharpe is None else f'{sharpe:.2f}'} | {c.strikes} |"
        )
    lines.append(f"| Cash | | {allocation.cash:.0%} | | | |")
    if not live:
        lines += ["", "No live strategies right now, so the account stays in cash."]
    bench = [c for c in checks if not c.retired and c.status == "bench"]
    if bench:
        info = state.get("bench", {})
        lines += ["", "**On the bench** (rechecked daily, back when a slot opens)", ""]
        for c in sorted(bench, key=lambda c: -(c.holdout.get("sharpe") or -99)):
            since = info.get(c.name, {}).get("date", "")
            lines.append(f"- {c.name}, since {since}: {'passes' if c.passed else 'misses'} today")
    retired = state.get("retired", {})
    if retired:
        lines += ["", "**Retired**", ""]
        for name, info in sorted(retired.items(), key=lambda kv: kv[1]["date"], reverse=True)[:10]:
            lines.append(f"- {name}, {info['date']}: {info['reason'] or info['stage']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ai-rounds", type=int, default=3, help="new AI rounds (default 3)")
    parser.add_argument("--daily-cap", type=int, default=40, help="max agent calls per day")
    parser.add_argument("--model", default=None)
    parser.add_argument("--synthetic", action="store_true", help="made-up bars, no Alpaca")
    parser.add_argument("--dry-run", action="store_true", help="fake agents, no Claude calls")
    parser.add_argument("--submit", action="store_true", help="send orders to the paper account")
    parser.add_argument(
        "--roster-cap", type=int, default=ROSTER_CAP, help="most strategies live at once"
    )
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.submit and args.synthetic:
        parser.error("--submit can't be used with --synthetic")

    now = datetime.now(UTC)
    paths = pipeline.Paths(Path(args.root))

    # Data
    if args.synthetic:
        bars = synthetic_universe()
    elif not have_alpaca_keys():
        warn(
            "Skipping today's run: add the ALPACA_API_KEY and ALPACA_SECRET_KEY secrets "
            "(paper keys) to the repo."
        )
        return 0
    else:
        bars = load_bars(DEFAULT_SYMBOLS, refresh=True)

    # 1. New AI rounds
    print("== 1. New strategies ==")
    if args.ai_rounds > 0:
        ready, why = (True, "") if args.dry_run else claude_ready()
        if ready:
            propose, review = run_round.make_agents(args.dry_run, args.daily_cap, args.model)
            run_round.run_rounds(bars, args.ai_rounds, propose=propose, review=review, paths=paths)
        else:
            warn(f"Skipping AI rounds: {why}. The recheck, weights and orders still run.")

    # 2. Recheck
    print("\n== 2. Recheck ==")
    checks = recheck(bars, paths, now=now)
    for c in checks:
        status = "retired" if c.retired else ("passes" if c.passed else f"miss {c.strikes}")
        where = "" if c.retired else f" ({c.status})"
        print(f"{c.name}{where}: {status}{'' if c.passed else ' - ' + '; '.join(c.reasons)}")
    if not checks:
        print("No approved strategies yet.")
    roster = update_roster(checks, paths, cap=args.roster_cap, now=now)
    for move in roster.moves:
        print(f"Roster: {move}")
    print(
        f"Live: {len(roster.live)} of at most {args.roster_cap}; on the bench: {len(roster.bench)}"
    )
    for name, ends in roster.probation.items():
        print(f"{name}: on probation until {ends}")

    # 3. Weights
    print("\n== 3. Weights ==")
    live = [c for c in checks if not c.retired and c.status == "live"]
    returns = {c.name: daily_returns(c.positions, bars)[0] for c in live if c.positions}
    allocation = allocate(
        returns,
        min_for={c.name for c in live if c.passed},
        probation=set(roster.probation),
    )
    for name, w in sorted(allocation.weights.items(), key=lambda kv: -kv[1]):
        print(f"{name}: {w:.0%}")
    print(f"cash: {allocation.cash:.0%}")
    record = {"ts": now.isoformat(timespec="seconds"), **allocation.as_dict()}
    paths.allocation.parent.mkdir(parents=True, exist_ok=True)
    paths.allocation.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with paths.allocation_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    # 4. Orders
    print("\n== 4. Orders ==")
    order_args = ["--approved", str(paths.approved), "--allocation", str(paths.allocation)]
    if args.synthetic:
        order_args.append("--synthetic")
    else:
        order_args.append("--log-equity")
    if args.submit:
        order_args += ["--submit", "--yes"]
    plan_orders.main(order_args)

    if args.update_readme:
        run_round.update_readme(pipeline.results_markdown(paths))
        run_round.update_readme(
            live_markdown(checks, allocation, roster, paths, now), LIVE_START, LIVE_END
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
