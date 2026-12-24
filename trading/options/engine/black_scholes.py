"""The standard formula that links an option's price to how much the stock is expected to move
(its implied volatility). Used to measure implied volatility, and to estimate a price when a
contract didn't trade."""

from __future__ import annotations

import math

RATE = 0.04  # yearly interest rate; option prices of a few weeks barely depend on it


def _cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def price(kind: str, stock: float, strike: float, days: float, volatility: float) -> float:
    t = max(days, 0) / 365
    if t <= 0 or volatility <= 0:
        gap = stock - strike if kind == "C" else strike - stock
        return max(gap, 0.0)
    spread = volatility * math.sqrt(t)
    d1 = (math.log(stock / strike) + (RATE + volatility**2 / 2) * t) / spread
    d2 = d1 - spread
    later = strike * math.exp(-RATE * t)
    if kind == "C":
        return stock * _cdf(d1) - later * _cdf(d2)
    return later * _cdf(-d2) - stock * _cdf(-d1)


def implied_volatility(
    kind: str, option_price: float, stock: float, strike: float, days: float
) -> float | None:
    """The volatility that explains this price, or None if no sensible one does."""
    low, high = 0.02, 5.0
    if days <= 0 or not (
        price(kind, stock, strike, days, low)
        < option_price
        < price(kind, stock, strike, days, high)
    ):
        return None
    for _ in range(50):
        mid = (low + high) / 2
        if price(kind, stock, strike, days, mid) < option_price:
            low = mid
        else:
            high = mid
    return (low + high) / 2
