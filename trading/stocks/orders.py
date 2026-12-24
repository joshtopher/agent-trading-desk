"""Send a planned set of stock orders to the paper account."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from trading.core.paths import Paths
from trading.stocks.planner import OrderPlan

ORDER_LOG = Paths(desk="stocks").orders


def submit(plan: OrderPlan, client, log: Path = ORDER_LOG) -> list[dict]:
    """Send each planned order as a day market order and log what Alpaca answered."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    if plan.blocked:
        return []
    log.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for order in plan.orders:
        request = MarketOrderRequest(
            symbol=order.symbol,
            qty=order.qty,
            side=OrderSide.BUY if order.side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "symbol": order.symbol,
            "side": order.side,
            "qty": order.qty,
            "price": order.price,
            "avg_cost": order.avg_cost,
            "loss": order.loss,
            "closed_position": order.closed_position,
        }
        try:
            placed = client.submit_order(request)
            entry |= {"ok": True, "id": str(placed.id), "status": str(placed.status)}
        except Exception as exc:  # keep going; one rejected order shouldn't stop the rest
            entry |= {"ok": False, "error": str(exc)[:300]}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        results.append(entry)
    return results
