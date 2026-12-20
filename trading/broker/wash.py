"""The wash sale rule across the whole paper account.

The tax rule looks at the account, not at one strategy: a loss sale is a "wash sale" when the
same stock was bought within 30 days before or after it. Strategies share stocks, so the
order planner guards the account as a whole, using the order log (runs/orders.jsonl, every
order this account sent):

- No buying a stock within 30 days after the account sold it at a loss.
- When the account sells a stock at a loss while holding shares bought in the last 30 days,
  it sells the whole position instead.

wash_sale_report() rechecks the log afterwards and lists any wash sale that slipped through,
with the loss the rule would block. It should read zero.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

WINDOW_DAYS = 30
ORDER_LOG = Path("runs/orders.jsonl")


def read_orders(log: Path = ORDER_LOG) -> list[dict]:
    if not log.exists():
        return []
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x]
    return [r for r in rows if r.get("ok")]


def _when(order: dict) -> datetime:
    return datetime.fromisoformat(order["ts"])


def guard(orders: list[dict], now: datetime | None = None) -> tuple[dict[str, str], set[str]]:
    """({stock: day buying is allowed again}, stocks bought in the last 30 days)."""
    now = now or datetime.now(UTC)
    window = timedelta(days=WINDOW_DAYS)
    blocked, recent_buys = {}, set()
    for o in orders:
        age = now - _when(o)
        if age > window:
            continue
        if o["side"] == "sell" and o.get("loss"):
            until = (_when(o) + window).date().isoformat()
            blocked[o["symbol"]] = max(until, blocked.get(o["symbol"], ""))
        elif o["side"] == "buy":
            recent_buys.add(o["symbol"])
    return blocked, recent_buys


def wash_sale_report(orders: list[dict]) -> dict:
    """Every loss sale with a buy of the same stock within 30 days before or after it."""
    window = timedelta(days=WINDOW_DAYS)
    flagged = []
    for sale in orders:
        if sale["side"] != "sell" or not sale.get("loss"):
            continue
        t = _when(sale)
        buys = [
            o
            for o in orders
            if o["side"] == "buy"
            and o["symbol"] == sale["symbol"]
            and abs(_when(o) - t) <= window
            and o is not sale
            and not (_when(o) < t and sale.get("closed_position"))
        ]
        if buys:
            blocked = max(sale.get("avg_cost", 0.0) - sale.get("price", 0.0), 0.0) * sale["qty"]
            flagged.append(
                {
                    "symbol": sale["symbol"],
                    "sold_on": t.date().isoformat(),
                    "qty": sale["qty"],
                    "blocked_loss_usd": round(blocked, 2),
                    "rebought_on": sorted({_when(b).date().isoformat() for b in buys}),
                }
            )
    return {
        "wash_sales": len(flagged),
        "blocked_loss_usd": round(sum(f["blocked_loss_usd"] for f in flagged), 2),
        "flagged": flagged,
    }
