"""Made-up option prices every 15 minutes, for tests. No network needed."""

from __future__ import annotations

import pandas as pd

from trading.options.engine import black_scholes
from trading.options.engine.synthetic import VOLATILITY
from trading.options.structures import Contract


class SyntheticBetPrices:
    def __init__(self, minutes: dict[str, pd.DataFrame]):
        self._closes = {s: t["close"].iloc[::15] for s, t in minutes.items()}

    def paths(self, spans):
        out = {}
        for name, (first, last) in spans.items():
            c = Contract.parse(name)
            stock = self._closes[c.stock]
            stock = stock[(stock.index >= first) & (stock.index < last + pd.Timedelta(days=1))]
            end = pd.Timestamp(c.expiry) + pd.Timedelta(hours=16)
            price = pd.Series(
                [
                    black_scholes.price(
                        c.kind, float(p), c.strike, (end - t).total_seconds() / 86400, VOLATILITY
                    )
                    for t, p in stock.items()
                ],
                index=stock.index,
                dtype=float,
            )
            price = price[price >= 0.01]
            out[name] = pd.DataFrame(
                {"high": price * 1.02, "low": price * 0.98, "price": price, "volume": 1000.0}
            )
        return out
