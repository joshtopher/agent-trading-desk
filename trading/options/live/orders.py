"""Orders for programs that run on GitHub, which starts runs late, twice or never.

Nothing is remembered between runs: the broker's own list of orders is the memory. Every order
carries a name made from the group, the strategy, the bet and the step, like
"trial.choppy.BAC-20261228.call1", and the broker refuses a second order with the same name. So
two runs at once, or a run that starts over, can't send the same order twice.

Only the options PAPER account is ever used, and every order can only open a position that is
covered, or close one that is held.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trading.options.engine.backtest import FEE, WASH_DAYS
from trading.options.live.feed import _new_york
from trading.options.structures import CONTRACT, Contract

GROUPS = ("bigbet", "trial")
OVER = {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}


def is_option(symbol: str) -> bool:
    return len(symbol) > 15


@dataclass
class Order:
    """One of our orders at the broker."""

    id: str
    group: str
    strategy: str
    key: str  # which bet or position it belongs to
    step: str  # what it's for, and which try: buy1C, target20261228, call2...
    symbol: str  # a contract, or a stock
    side: str
    qty: int
    filled: int
    price: float
    status: str
    at: pd.Timestamp  # New York time

    @property
    def over(self) -> bool:
        return self.status in OVER

    @property
    def cash(self) -> float:
        """Money in (or out, if negative) from what filled, fees included."""
        if is_option(self.symbol):
            each, fee = self.price * CONTRACT, FEE
        else:
            each, fee = self.price, 0.0
        return self.filled * (-(each + fee) if self.side == "buy" else each - fee)


def name_of(group: str, strategy: str, key: str, step: str) -> str:
    return f"{group}.{strategy}.{key}.{step}"


def read_orders(client) -> list[Order]:
    """Every order of ours the broker has, oldest first."""
    from alpaca.common.enums import Sort
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    out, after = [], None
    while True:
        page = client.get_orders(
            GetOrdersRequest(
                status=QueryOrderStatus.ALL, limit=500, direction=Sort.ASC, after=after
            )
        )
        for o in page:
            parts = str(o.client_order_id or "").split(".")
            if len(parts) != 4 or parts[0] not in GROUPS:
                continue
            out.append(
                Order(
                    str(o.id),
                    *parts,
                    o.symbol,
                    _value(o.side),
                    int(float(o.qty or 0)),
                    int(float(o.filled_qty or 0)),
                    float(o.filled_avg_price or 0),
                    _value(o.status),
                    _new_york(o.submitted_at),
                )
            )
        if len(page) < 500:
            return out
        after = page[-1].submitted_at


def _value(x) -> str:
    return str(getattr(x, "value", x))


def stock_of(symbol: str) -> str:
    return Contract.parse(symbol).stock if is_option(symbol) else symbol


def busy_stocks(orders: list[Order], today: pd.Timestamp) -> set[str]:
    """Stocks no strategy may open anything on: one has a position or an order there, or lost
    money there in the last 30 days (the US wash sale rule, which counts the whole account)."""
    bets: dict[tuple, list[Order]] = {}
    out = set()
    for o in orders:
        if not o.over:
            out.add(stock_of(o.symbol))
        if o.filled:
            bets.setdefault((o.group, o.strategy, o.key), []).append(o)
    for rows in bets.values():
        held: dict[str, int] = {}
        ended = max(o.at.normalize() for o in rows)
        for o in rows:
            held[o.symbol] = held.get(o.symbol, 0) + (o.filled if o.side == "buy" else -o.filled)
        for symbol, qty in held.items():
            if qty and is_option(symbol):
                expiry = pd.Timestamp(Contract.parse(symbol).expiry)
                if expiry < today:  # it ended worth nothing
                    held[symbol] = 0
                    ended = max(ended, expiry)
        lost = sum(o.cash for o in rows) < 0
        if any(held.values()) or (lost and today < ended + WASH_DAYS):
            out.add(stock_of(rows[0].symbol))
    return out


class Broker:
    """Sends to the options paper account. In practice mode it only says what it would send."""

    def __init__(self, client, *, send: bool):
        self.client = client
        self.send = send

    def order(self, name: str, symbol: str, side: str, qty: int, price: float | None, *, opening):
        """One order, good for today: at `price` or better, or at the going price for shares
        (price None). False if the broker already has one by this name, or refuses it."""
        from alpaca.trading.enums import PositionIntent, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        if not self.send:
            return True
        common = {
            "symbol": symbol,
            "qty": qty,
            "side": side,
            "time_in_force": TimeInForce.DAY,
            "client_order_id": name,
        }
        if is_option(symbol):
            common["position_intent"] = PositionIntent(
                f"{side}_to_{'open' if opening else 'close'}"
            )
        request = (
            MarketOrderRequest(**common)
            if price is None
            else LimitOrderRequest(limit_price=price, **common)
        )
        try:
            self.client.submit_order(request)
        except Exception as exc:
            print(f"The broker refused {name}: {str(exc)[:200]}")
            return False
        return True

    def cancel(self, order: Order) -> None:
        if not self.send:
            return
        try:
            self.client.cancel_order_by_id(order.id)
        except Exception as exc:
            print(f"Couldn't cancel {order.strategy} {order.step}: {str(exc)[:120]}")

    def dont_exercise(self, contract: str) -> None:
        """Tell the broker not to turn this option into shares when it ends. Shares could lose
        more than the bet cost."""
        if not self.send:
            return
        try:
            self.client.post(f"/positions/{contract}/do-not-exercise")
        except Exception as exc:
            print(f"Couldn't set {contract} to not be exercised: {str(exc)[:120]}")


def next_try(orders: list[Order], step: str) -> tuple[int, Order | None]:
    """(the number of the next try at this step, the try that's still waiting if there is one).
    `orders`: the ones of this bet."""
    mine = [o for o in orders if o.step.startswith(step) and o.step[len(step) :].isdigit()]
    waiting = next((o for o in mine if not o.over), None)
    return max((int(o.step[len(step) :]) for o in mine), default=0) + 1, waiting


def tick(price: float, *, down: bool = False) -> float:
    """A price the exchange accepts: whole cents under $3, else steps of 5 cents."""
    step = 1 if price < 3 else 5
    cents = price * 100 / step
    cents = int(cents + 1e-6) if down else -int(-(cents - 1e-6) // 1)
    return round(max(cents, 1) * step / 100, 2)
