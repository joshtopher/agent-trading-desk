"""A made-up options market for tests and dry runs: random stock prices, and option prices
from the standard formula. No network needed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.options.engine import black_scholes
from trading.options.engine.market import FULL_DAY, OPEN, OptionsMarket
from trading.options.structures import Contract

VOLATILITY = 0.35


def synthetic_market(symbols=("SPY", "AAA", "BBB"), n_days: int = 200, seed: int = 0):
    days = pd.bdate_range("2024-02-01", periods=n_days)
    index = pd.DatetimeIndex(
        np.concatenate([pd.date_range(d + OPEN, periods=FULL_DAY, freq="min") for d in days]),
        name="time",
    )
    rng = np.random.default_rng(seed)
    step = VOLATILITY / np.sqrt(252 * FULL_DAY)
    minutes = {}
    for i, symbol in enumerate(symbols):
        close = (50 + 50 * i) * np.exp(np.cumsum(rng.normal(0, step, len(index))))
        open_ = np.concatenate(([close[0]], close[:-1]))
        minutes[symbol] = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close),
                "low": np.minimum(open_, close),
                "close": close,
                "volume": rng.integers(0, 5000, len(index)).astype(float),
            },
            index=index,
        )
    fridays = pd.date_range(days[0], days[-1] + pd.Timedelta(days=60), freq="W-FRI")
    expiries = {
        s: {f.strftime("%Y-%m-%d"): [float(k) for k in np.arange(10, 400, 1.0)] for f in fridays}
        for s in symbols
    }
    iv = pd.DataFrame(
        VOLATILITY + rng.normal(0, 0.05, (n_days, len(symbols))).clip(-0.2, 0.3),
        index=pd.DatetimeIndex(days, name="date"),
        columns=list(symbols),
    )
    return OptionsMarket(minutes, expiries, iv, SyntheticQuotes(minutes))


class SyntheticQuotes:
    """Answers like quotes.Quotes, from the formula instead of the market."""

    def __init__(self, minutes: dict[str, pd.DataFrame]):
        self._minutes = minutes

    def _price(self, symbol: str, when: pd.Timestamp, row: int) -> float:
        c = Contract.parse(symbol)
        stock = float(self._minutes[c.stock]["close"].iloc[row])
        days = (pd.Timestamp(c.expiry) + pd.Timedelta(hours=16) - when).total_seconds() / 86400
        return max(black_scholes.price(c.kind, stock, c.strike, days, VOLATILITY), 0.01)

    def fills(self, wanted):
        index = next(iter(self._minutes.values())).index
        rows = pd.Series(np.arange(len(index)), index=index)
        out = {}
        for contract, minute in set(wanted):
            p = self._price(contract, minute, int(rows[minute]))
            out[contract, minute] = (p * 1.01, p * 0.99, p)
        return out

    def closes(self, spans):
        index = next(iter(self._minutes.values())).index
        ends = pd.Series(np.arange(len(index)), index=index).groupby(index.normalize()).last()
        return {
            c: {d: self._price(c, index[r], int(r)) for d, r in ends.loc[a:b].items()}
            for c, (a, b) in spans.items()
        }
