"""Read the Alpaca PAPER account and send planned orders to it.

The client is always created with paper=True. There is no switch for live trading.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from trading.broker.planner import OrderPlan

ORDER_LOG = Path("runs/orders.jsonl")


@dataclass
class Account:
    equity: float
    last_equity: float
    positions: dict[str, float]
    avg_cost: dict[str, float] = field(default_factory=dict)


def paper_client():
    from alpaca.trading.client import TradingClient
    from dotenv import load_dotenv

    load_dotenv()
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (paper keys).")
    return TradingClient(key, secret, paper=True)


def read_account(client) -> Account:
    account = client.get_account()
    held = client.get_all_positions()
    positions = {p.symbol: float(p.qty) for p in held}
    avg_cost = {p.symbol: float(getattr(p, "avg_entry_price", 0) or 0) for p in held}
    return Account(float(account.equity), float(account.last_equity), positions, avg_cost)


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
