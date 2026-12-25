"""Send the latest order plan to the Alpaca PAPER account.

The live loop writes runs/stocks/order_plan.json and never sends anything. This script is the only
step that sends orders, and it refuses when:

- the plan was made from made-up data, or says no orders (kill switch, nothing to do)
- the plan is older than MAX_AGE_HOURS, so yesterday's plan is never sent
- the plan was already sent once
- the kill switch is on now
- the account's positions changed since the plan was made

It also leaves out any stock that already has an order waiting at the broker, so nothing is
bought or sold twice.

uv run python -m trading.stocks.send_orders            # checks, then asks before sending
uv run python -m trading.stocks.send_orders --yes      # no prompt (the trade workflow uses this)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from trading.core.kill_switch import kill_switch_on
from trading.core.paths import Paths
from trading.stocks.planner import OrderPlan

PATHS = Paths(desk="stocks")
PLAN_FILE = PATHS.runs / "order_plan.json"
SENT_LOG = PATHS.runs / "sent_plans.jsonl"
MAX_AGE_HOURS = 12


def sent_ids(log: Path = SENT_LOG) -> set[str]:
    if not log.exists():
        return set()
    return {json.loads(x)["plan"] for x in log.read_text(encoding="utf-8").splitlines() if x}


def refusal(
    plan: OrderPlan,
    positions: dict[str, float],
    *,
    now: datetime,
    already_sent: set[str],
    root: Path = Path("."),
) -> str:
    """Why this plan must not be sent, or "" if it can go."""
    if plan.synthetic:
        return "the plan was made from made-up data"
    if plan.blocked:
        return f"the plan says no orders: {plan.blocked}"
    if not plan.orders:
        return "the plan has no orders"
    if not plan.created:
        return "the plan has no creation time"
    age = now - datetime.fromisoformat(plan.created)
    if age > timedelta(hours=MAX_AGE_HOURS):
        return f"the plan is {age.total_seconds() / 3600:.0f} hours old, so it's stale"
    if plan.created in already_sent:
        return "this plan was already sent"
    if kill_switch_on(root):
        return "kill switch is on"
    planned = {k: float(v) for k, v in plan.account.get("positions", {}).items()}
    now_held = {k: float(v) for k, v in positions.items() if float(v) != 0}
    if {k: v for k, v in planned.items() if v != 0} != now_held:
        return "the account's positions changed since the plan was made"
    return ""


def drop_waiting(plan: OrderPlan, waiting: set[str]) -> list[str]:
    """Take out the orders for stocks that already have one waiting. Returns those stocks."""
    dropped = [o.symbol for o in plan.orders if o.symbol in waiting]
    plan.orders = [o for o in plan.orders if o.symbol not in waiting]
    return dropped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args(argv)

    if not PLAN_FILE.exists():
        print("No order plan yet. The live loop writes one each run.")
        return 0
    plan = OrderPlan.from_dict(json.loads(PLAN_FILE.read_text(encoding="utf-8")))

    from trading.core.alpaca_paper import paper_client, read_account, waiting_symbols
    from trading.stocks.orders import submit

    client = paper_client()
    account = read_account(client)
    why = refusal(plan, account.positions, now=datetime.now(UTC), already_sent=sent_ids())
    if why:
        print(f"Nothing was sent: {why}.")
        return 0
    dropped = drop_waiting(plan, waiting_symbols(client))
    if dropped:
        print(f"Left out, an earlier order is still waiting: {', '.join(dropped)}")
    if not plan.orders:
        print("Nothing was sent: every order in the plan has an earlier one still waiting.")
        return 0

    print(f"Plan from {plan.created}:")
    for o in plan.orders:
        print(f"{o.side.upper():4} {o.qty:>9g} {o.symbol:<6} ~${o.est_value:>10,.2f}  {o.reason}")
    if not args.yes:
        answer = input(f"Send these {len(plan.orders)} orders to your Alpaca PAPER account? [y/N] ")
        if answer.strip().lower() not in {"y", "yes"}:
            print("Nothing was sent.")
            return 0
    results = submit(plan, client)
    SENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SENT_LOG.open("a", encoding="utf-8") as f:
        entry = {
            "plan": plan.created,
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "sent": sum(r["ok"] for r in results),
            "orders": len(results),
        }
        f.write(json.dumps(entry) + "\n")
    ok = sum(r["ok"] for r in results)
    print(f"Sent {ok} of {len(results)} orders. Alpaca's answers are in runs/stocks/orders.jsonl.")
    for r in results:
        if not r["ok"]:
            print(f"  {r['side']} {r['qty']} {r['symbol']} failed: {r['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
