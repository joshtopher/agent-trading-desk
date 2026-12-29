"""The stock desk's daily loop. GitHub Actions runs it every weekday after the US close.

uv run python -m trading.stocks.live_loop --synthetic --dry-run   # made-up data, fake agents
uv run python -m trading.stocks.live_loop                         # real data and agents

The loop never sends orders. It writes runs/stocks/order_plan.json, and send_orders.py (the separate
"trade" workflow) sends that plan to the paper account.

Steps, in order:
1. New AI rounds (a few a day, under the daily cap).
2. Recheck every live and benched strategy on the newest data; retire the ones that keep
   failing, and keep at most --roster-cap strategies live (the weakest go to the bench).
3. Update each strategy's money sleeve: it grows or shrinks with its own results, up to 40%
   of the account (see trading/core/sleeves.py).
4. Plan orders to those weights under the risk limits and kill switch (sends nothing).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from trading.core import alpaca_paper, pipeline, sources
from trading.core.daily import live_markdown, recheck_and_fund
from trading.core.history import account_by_day, build_history
from trading.core.market import market_lines
from trading.core.paths import Paths
from trading.core.roster import ROSTER_CAP
from trading.core.rounds import claude_ready, run_rounds, update_readme, warn
from trading.core.wash import read_orders, wash_sale_report
from trading.stocks import plan_orders, run_round
from trading.stocks.desk import DESK
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe

LIVE_START, LIVE_END = "<!-- live:start -->", "<!-- live:end -->"


def account_equity(synthetic: bool) -> float:
    """The paper account's value, or a made-up $100,000 for synthetic runs."""
    if synthetic:
        return 100_000.0
    return alpaca_paper.read_account(alpaca_paper.paper_client()).equity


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
    paths = Paths(Path(args.root))

    # Data
    if args.synthetic:
        bars = synthetic_universe()
    elif not alpaca_paper.keys():
        warn(
            "Skipping today's run: add the ALPACA_API_KEY and ALPACA_SECRET_KEY secrets "
            "(paper keys) to the repo."
        )
        return 0
    else:
        bars = load_bars(DEFAULT_SYMBOLS, refresh=True)

    # 0. Signal sources (only the ones approved in sources.toml)
    if not args.synthetic:
        for line in sources.collect_approved(sorted(bars), paths.root):
            print(f"Signal source {line}")

    # 1. New AI rounds
    print("== 1. New strategies ==")
    if args.ai_rounds > 0:
        ready, why = (True, "") if args.dry_run else claude_ready()
        if ready:
            propose, review, fix = run_round.make_agents(
                args.dry_run, args.daily_cap, args.model, paths, bars
            )
            run_rounds(
                DESK,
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

    # 2. Recheck, 3. Sleeves
    checks, roster, ledger = recheck_and_fund(
        DESK,
        bars,
        paths,
        equity=account_equity(args.synthetic),
        roster_cap=args.roster_cap,
        now=now,
    )

    # 4. Orders
    print("\n== 4. Orders ==")
    order_args = ["--approved", str(paths.approved), "--allocation", str(paths.allocation)]
    if args.synthetic:
        order_args.append("--synthetic")
    else:
        order_args.append("--log-equity")
    plan_orders.main(order_args)

    # Dashboard data
    market = [] if args.synthetic else market_lines([a["date"] for a in account_by_day(paths)])
    data = build_history(
        DESK,
        bars,
        checks,
        roster,
        ledger,
        paths,
        roster_cap=args.roster_cap,
        now=now,
        market=market,
    )
    print(f"\nDashboard data: {len(data['strategies'])} strategies written to {paths.site}")
    report = wash_sale_report(read_orders(paths.orders))
    report["updated"] = now.isoformat(timespec="seconds")
    wash_file = paths.site / "wash_sales.json"
    wash_file.parent.mkdir(parents=True, exist_ok=True)
    wash_file.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"Wash sales found in the order log: {report['wash_sales']} (should be 0)")

    if args.update_readme:
        update_readme(pipeline.results_markdown(paths), run_round.START, run_round.END)
        update_readme(live_markdown(ledger, roster, checks, paths, now), LIVE_START, LIVE_END)
    return 0


if __name__ == "__main__":
    sys.exit(main())
