"""Version 3: the daily live loop. GitHub Actions runs it every weekday after the US close.

uv run python live_loop.py --synthetic --dry-run   # made-up data, fake agents, no orders
uv run python live_loop.py                         # real data; AI rounds if Claude is set up

The loop never sends orders. It writes runs/order_plan.json, and send_orders.py (the separate
"trade" workflow) sends that plan to the paper account.

Steps, in order:
1. New AI rounds (a few a day, under the daily cap).
2. Recheck every live and benched strategy on the newest data; retire the ones that keep
   failing, and keep at most --roster-cap strategies live (the weakest go to the bench).
3. Update each strategy's money sleeve: it grows or shrinks with its own results, up to 40%
   of the account (see trading/live/sleeves.py).
4. Plan orders to those weights under the risk limits and kill switch (sends nothing).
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
from trading.live import sleeves
from trading.live.history import build_history
from trading.live.recheck import load_state, recheck
from trading.live.roster import ROSTER_CAP, Roster, update_roster

LIVE_START, LIVE_END = "<!-- live:start -->", "<!-- live:end -->"
IN_ACTIONS = os.getenv("GITHUB_ACTIONS") == "true"


def account_equity(synthetic: bool) -> float:
    """The paper account's value, or a made-up $100,000 for synthetic runs."""
    if synthetic:
        return 100_000.0
    from trading.broker.alpaca_paper import paper_client, read_account

    return read_account(paper_client()).equity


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


def live_markdown(ledger, roster: Roster, checks, paths: pipeline.Paths, now: datetime) -> str:
    state = load_state(paths)
    lines = [f"Last run: {now:%Y-%m-%d %H:%M} UTC."]
    equity_log = paths.root / plan_orders.EQUITY_LOG
    if equity_log.exists():
        rows = [json.loads(x) for x in equity_log.read_text(encoding="utf-8").splitlines() if x]
        if rows:
            first, last = rows[0]["equity"], rows[-1]["equity"]
            change = last / first - 1 if first else 0.0
            lines.append(f"Paper account: ${last:,.2f} ({change:+.1%} since the first run).")
    lines += [
        "",
        f"{len(roster.live)} strategies trading, {len(roster.bench)} on the bench. "
        "Gain is each sleeve's own return since it opened.",
        "",
        "| Strategy | Status | Sleeve | Share | Gain | Sharpe today |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    shares = ledger.shares()
    by_name = {c.name: c for c in checks}
    for name, s in sorted(ledger.sleeves.items(), key=lambda kv: -kv[1]["dollars"]):
        c = by_name.get(name)
        sharpe = c.holdout.get("sharpe") if c and c.holdout else None
        status = f"probation until {roster.probation[name]}" if name in roster.probation else "live"
        gain = s["dollars"] / s["invested"] - 1 if s["invested"] else 0.0
        lines.append(
            f"| {name} | {status} | ${s['dollars']:,.0f} | {shares[name]:.0%} | {gain:+.1%} | "
            f"{'' if sharpe is None else f'{sharpe:.2f}'} |"
        )
    cash = ledger.reserve / ledger.total if ledger.total else 1.0
    lines.append(f"| Unused cash | | ${ledger.reserve:,.0f} | {cash:.0%} | | |")
    if not ledger.sleeves:
        lines += ["", "No live strategies right now, so the account stays in cash."]
    bench = [c for c in checks if not c.retired and c.status == "bench"]
    if bench:
        info = state.get("bench", {})
        lines += ["", "**On the bench** (rechecked daily, back when a spot opens)", ""]
        for c in sorted(bench, key=lambda c: -(c.holdout.get("sharpe") or -99)):
            since = info.get(c.name, {}).get("date", "")
            lines.append(f"- {c.name}, since {since}: {'passes' if c.passed else 'misses'} today")
    in_play = set(ledger.sleeves) | {c.name for c in bench}
    retired = {k: v for k, v in state.get("retired", {}).items() if k not in in_play}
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
    parser.add_argument(
        "--roster-cap", type=int, default=ROSTER_CAP, help="most strategies live at once"
    )
    parser.add_argument(
        "--require-sources",
        default="",
        help="comma-separated signal sources; each new idea must use one, in turn",
    )
    parser.add_argument(
        "--stop-when-full", action="store_true", help="stop AI rounds once the roster is full"
    )
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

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

    # 0. Signal sources (only the ones approved in sources.toml)
    from trading.sources.registry import collect_approved

    if not args.synthetic:
        for line in collect_approved(sorted(bars), paths.root):
            print(f"Signal source {line}")

    # 1. New AI rounds
    print("== 1. New strategies ==")
    if args.ai_rounds > 0:
        ready, why = (True, "") if args.dry_run else claude_ready()
        if ready:
            propose, review, fix = run_round.make_agents(args.dry_run, args.daily_cap, args.model)
            run_round.run_rounds(
                bars,
                args.ai_rounds,
                propose=propose,
                review=review,
                paths=paths,
                fix=fix,
                stop_at_live=args.roster_cap if args.stop_when_full else None,
                require_sources=[s for s in args.require_sources.split(",") if s] or None,
            )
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

    # 3. Sleeves
    print("\n== 3. Sleeves ==")
    index = next(iter(bars.values())).index
    equity = account_equity(args.synthetic)
    returns = {c.name: daily_returns(c.positions, bars)[0] for c in checks if c.positions}
    ledger = sleeves.load(paths.sleeves, equity)
    sleeves.mark_to_market(ledger, returns, index[-1])
    sleeves.rescale(ledger, equity)
    events = sleeves.reconcile(
        ledger,
        roster.live,
        roster.probation,
        cap=args.roster_cap,
        today=now.date().isoformat(),
        applied_through=index[-2].strftime("%Y-%m-%d"),
    )
    ledger.updated = now.isoformat(timespec="seconds")
    sleeves.save(ledger, paths.sleeves)
    for event in events:
        print(event)
    shares = ledger.shares()
    for name, s in sorted(ledger.sleeves.items(), key=lambda kv: -kv[1]["dollars"]):
        print(f"{name}: ${s['dollars']:,.0f} ({shares[name]:.0%})")
    cash_share = ledger.reserve / ledger.total if ledger.total else 1.0
    print(f"reserve (cash): ${ledger.reserve:,.0f} ({cash_share:.0%})")
    record = {
        "ts": now.isoformat(timespec="seconds"),
        "weights": {k: round(v, 4) for k, v in shares.items()},
        "cash": round(cash_share, 4),
        "events": events,
    }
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
    plan_orders.main(order_args)

    # Dashboard data
    data = build_history(bars, checks, roster, ledger, paths, roster_cap=args.roster_cap, now=now)
    print(f"\nDashboard data: {len(data['strategies'])} strategies written to site/data/")
    from trading.broker.wash import read_orders, wash_sale_report

    report = wash_sale_report(read_orders(paths.root / "runs/orders.jsonl"))
    report["updated"] = now.isoformat(timespec="seconds")
    wash_file = paths.root / "site/data/wash_sales.json"
    wash_file.parent.mkdir(parents=True, exist_ok=True)
    wash_file.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"Wash sales found in the order log: {report['wash_sales']} (should be 0)")

    if args.update_readme:
        run_round.update_readme(pipeline.results_markdown(paths))
        run_round.update_readme(
            live_markdown(ledger, roster, checks, paths, now), LIVE_START, LIVE_END
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
