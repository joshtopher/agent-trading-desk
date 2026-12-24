"""Two ways to trade the options paper account: for practice, or for real (still fake money).

PracticeBroker only pretends: it "fills" at the current buy or sell price and sends nothing.
PaperBroker sends limit orders to the Alpaca paper account. There is no live trading.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from trading.options.structures import STRUCTURES

FILL_WAIT_S = 20


class NotFilled(RuntimeError):
    """The order didn't go through; the account didn't change."""


@dataclass
class Filled:
    prices: list[float]  # per share, one per option leg
    stock: float  # price of the shares, when there are any
    qty: int  # units that went through, which can be fewer than asked


class PracticeBroker:
    sends = False

    def open(self, structure, contracts, qty, prices, stock):
        return Filled(list(prices), stock, qty)

    def close(self, structure, contracts, qty, prices, stock):
        return Filled(list(prices), stock, qty)


class PaperBroker:
    sends = True

    def __init__(self, client, wait_s: float = FILL_WAIT_S, sleep=time.sleep):
        self.client = client
        self.wait_s = wait_s
        self._sleep = sleep

    def open(self, structure, contracts, qty, prices, stock):
        s = STRUCTURES[structure]
        if s.shares:
            stock = self._shares("buy", contracts[0], qty * s.shares)
        try:
            fills, done = self._options(s, contracts, qty, prices, opening=True)
        except NotFilled:
            if s.shares:  # don't keep shares whose call never sold
                self._shares("sell", contracts[0], qty * s.shares)
            raise
        if s.shares and done < qty:
            self._shares("sell", contracts[0], (qty - done) * s.shares)
        return Filled(fills, stock, done)

    def close(self, structure, contracts, qty, prices, stock):
        s = STRUCTURES[structure]
        fills, done = self._options(s, contracts, qty, prices, opening=False)
        if s.shares:
            stock = self._shares("sell", contracts[0], done * s.shares)
        return Filled(fills, stock, done)

    def _options(self, s, contracts, qty, prices, *, opening) -> tuple[list[float], int]:
        from alpaca.trading.enums import OrderClass, PositionIntent, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, OptionLegRequest

        intents = {
            (True, True): PositionIntent.BUY_TO_OPEN,
            (True, False): PositionIntent.SELL_TO_OPEN,
            (False, True): PositionIntent.BUY_TO_CLOSE,
            (False, False): PositionIntent.SELL_TO_CLOSE,
        }
        buys = [(leg.side > 0) == opening for leg in s.legs]
        common = {"qty": qty, "time_in_force": TimeInForce.DAY}
        if len(contracts) == 1:
            request = LimitOrderRequest(
                symbol=contracts[0].symbol,
                position_intent=intents[opening, buys[0]],
                side="buy" if buys[0] else "sell",
                limit_price=round(prices[0], 2),
                **common,
            )
        else:
            # Alpaca's sign for the whole package: positive is paid, negative is received.
            net = sum(p if buy else -p for p, buy in zip(prices, buys, strict=True))
            request = LimitOrderRequest(
                order_class=OrderClass.MLEG,
                legs=[
                    OptionLegRequest(
                        symbol=c.symbol, ratio_qty=1, position_intent=intents[opening, buy]
                    )
                    for c, buy in zip(contracts, buys, strict=True)
                ],
                limit_price=round(net, 2),
                **common,
            )
        order = self._send(request)
        by_symbol = {leg.symbol: leg.filled_avg_price for leg in getattr(order, "legs", None) or []}
        if len(contracts) == 1:
            by_symbol = {contracts[0].symbol: order.filled_avg_price}
        fills = [
            float(by_symbol.get(c.symbol) or p) for c, p in zip(contracts, prices, strict=True)
        ]
        return fills, int(float(getattr(order, "filled_qty", None) or qty))

    def _shares(self, side, contract, shares) -> float:
        from alpaca.trading.enums import TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        request = MarketOrderRequest(
            symbol=contract.stock, qty=shares, side=side, time_in_force=TimeInForce.DAY
        )
        return float(self._send(request).filled_avg_price)

    def _send(self, request):
        """Send an order and wait for it. Cancels what's left if it doesn't fill in time."""
        try:
            order = self.client.submit_order(request)
        except Exception as exc:
            raise NotFilled(str(exc)[:300]) from exc
        waited = 0.0
        while _status(order) != "filled":
            if _status(order) in {"canceled", "expired", "rejected", "suspended"}:
                raise NotFilled(f"order {_status(order)}")
            if waited >= self.wait_s:
                try:
                    self.client.cancel_order_by_id(order.id)
                except Exception:
                    pass  # it may have filled just now; the next look decides
                self._sleep(1)
                order = self.client.get_order_by_id(order.id)
                if _status(order) == "filled" or float(order.filled_qty or 0) >= 1:
                    break
                raise NotFilled(f"no fill in {self.wait_s:g} seconds")
            self._sleep(1)
            waited += 1
            order = self.client.get_order_by_id(order.id)
        return order


def _status(order) -> str:
    return str(getattr(order.status, "value", order.status))
