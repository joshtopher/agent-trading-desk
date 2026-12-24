"""The kinds of option positions a strategy can hold, and how each one is built.

Every kind is a list of legs. A leg buys (+1) or sells (-1) one call or put. Its strike is set
by how far it sits from today's price, measured in expected moves: how far the options market
thinks the stock could move by the expiry. 0 is today's price, +1 is one expected move above.

Every sold option here is covered: by a bought option further out, by 100 shares, or by enough
cash to buy the shares. Alpaca doesn't allow the uncovered kind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CONTRACT = 100  # shares per option contract


@dataclass(frozen=True)
class Leg:
    kind: str  # "C" (call) or "P" (put)
    side: int  # +1 bought, -1 sold
    distance: float  # strike, in expected moves from today's price


@dataclass(frozen=True)
class Structure:
    name: str
    legs: tuple[Leg, ...]
    bet: str  # what it bets on, in plain words
    most_lost: str  # the most it can lose, in plain words
    shares: int = 0  # shares held next to the options


STRUCTURES = {
    s.name: s
    for s in (
        Structure("long_call", (Leg("C", 1, 0),), "the stock rises soon", "what it paid"),
        Structure("long_put", (Leg("P", 1, 0),), "the stock falls soon", "what it paid"),
        Structure(
            "bull_call_spread",
            (Leg("C", 1, 0), Leg("C", -1, 1.0)),
            "the stock rises, up to a point",
            "what it paid",
        ),
        Structure(
            "bear_put_spread",
            (Leg("P", 1, 0), Leg("P", -1, -1.0)),
            "the stock falls, up to a point",
            "what it paid",
        ),
        Structure(
            "bull_put_spread",
            (Leg("P", -1, -0.5), Leg("P", 1, -1.25)),
            "the stock doesn't fall much; it's paid up front",
            "the gap between the strikes, minus what it was paid",
        ),
        Structure(
            "bear_call_spread",
            (Leg("C", -1, 0.5), Leg("C", 1, 1.25)),
            "the stock doesn't rise much; it's paid up front",
            "the gap between the strikes, minus what it was paid",
        ),
        Structure(
            "straddle",
            (Leg("C", 1, 0), Leg("P", 1, 0)),
            "a big move, either way",
            "what it paid",
        ),
        Structure(
            "iron_condor",
            (Leg("P", 1, -1.75), Leg("P", -1, -1.0), Leg("C", -1, 1.0), Leg("C", 1, 1.75)),
            "the stock stays in a range; it's paid up front",
            "the wider gap between strikes, minus what it was paid",
        ),
        Structure(
            "covered_call",
            (Leg("C", -1, 0.75),),
            "the stock stays flat or rises a little; it owns 100 shares and is paid up front",
            "same as owning the shares, minus what it was paid",
            shares=CONTRACT,
        ),
        Structure(
            "cash_secured_put",
            (Leg("P", -1, -0.75),),
            "the stock doesn't fall much; it's paid up front",
            "the cost of 100 shares at the strike, minus what it was paid",
        ),
    )
}


@dataclass(frozen=True)
class Contract:
    """One listed option. Its symbol is the standard one, like SPY240315C00510000."""

    stock: str
    expiry: str  # YYYY-MM-DD
    kind: str
    strike: float

    @property
    def symbol(self) -> str:
        y, m, d = self.expiry.split("-")
        return f"{self.stock}{y[2:]}{m}{d}{self.kind}{round(self.strike * 1000):08d}"

    @classmethod
    def parse(cls, symbol: str) -> Contract:
        stock, rest = symbol[:-15], symbol[-15:]
        expiry = f"20{rest[:2]}-{rest[2:4]}-{rest[4:6]}"
        return cls(stock, expiry, rest[6], int(rest[7:]) / 1000)

    def worth_at_expiry(self, price: float) -> float:
        """What it's worth per share if exercised now at this stock price."""
        gap = price - self.strike if self.kind == "C" else self.strike - price
        return max(gap, 0.0)


def expected_move(price: float, volatility: float, days: float) -> float:
    return price * volatility * math.sqrt(max(days, 1) / 365)


def pick_contracts(
    structure: Structure,
    stock: str,
    price: float,
    volatility: float,
    expiry: str,
    days: float,
    strikes: dict[str, list[float]],
) -> list[Contract] | None:
    """The contracts closest to the structure's strikes, or None if they don't fit (two legs of
    one kind landing on the same strike). `strikes` holds the ones to pick from: {"C": calls,
    "P": puts}."""
    move = expected_move(price, volatility, days)
    picked = []
    for leg in structure.legs:
        if not strikes[leg.kind]:
            return None
        [strike] = nearest(strikes[leg.kind], price + leg.distance * move, 1)
        picked.append(Contract(stock, expiry, leg.kind, strike))
    if len({c.symbol for c in picked}) < len(picked):
        return None
    return picked


def nearest(strikes: list[float], want: float, count: int) -> list[float]:
    return sorted(strikes, key=lambda k: (abs(k - want), k))[:count]


def money_needed(
    structure: Structure, contracts: list[Contract], fills: list[float], price: float
) -> float:
    """Cash one unit ties up: what it pays, or the most it could lose if it's paid up front."""
    paid = sum(leg.side * p for leg, p in zip(structure.legs, fills, strict=True)) * CONTRACT
    if structure.shares:
        return structure.shares * price + paid
    if structure.name == "cash_secured_put":
        return contracts[0].strike * CONTRACT + paid
    if paid > 0:
        return paid
    gaps = {}
    for leg, c in zip(structure.legs, contracts, strict=True):
        gaps.setdefault(leg.kind, []).append(c.strike)
    widest = max(max(k) - min(k) for k in gaps.values())
    return max(widest * CONTRACT + paid, 1.0)
