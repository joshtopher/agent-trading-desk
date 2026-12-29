"""Risk-only sizing: slow stock volatility, fast market turbulence.

Invested by default. Each stock gets a volatility budget, measured slowly,
and the whole book is scaled down quickly when the market turns turbulent.
"""

import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    fast = 20            # market volatility window: react quickly to turmoil
    slow = 63            # stock volatility window: a slow-moving trait
    market_level = 0.15  # market volatility above this cuts exposure
    stock_level = 0.30   # stock volatility above this gets a smaller position
    band = 0.25          # smallest change in target worth trading

    annual = math.sqrt(252)
    stock_returns = bars["close"].pct_change()
    market_returns = bars["mkt_close"].pct_change()
    stock_vol = stock_returns.ewm(span=slow, min_periods=fast).std() * annual
    market_vol = market_returns.ewm(span=fast, min_periods=fast).std() * annual

    market_scale = ((market_level / market_vol) ** 2).clip(upper=1.0)
    stock_size = (stock_level / stock_vol).clip(upper=1.0)
    target = (market_scale * stock_size).fillna(0.0).clip(0.0, 1.0).to_numpy()

    position = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target):
        if abs(want - held) >= band:
            held = want
        position[i] = held

    return pd.Series(position, index=bars.index)
