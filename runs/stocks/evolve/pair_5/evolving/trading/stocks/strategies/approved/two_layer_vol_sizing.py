"""Two-layer volatility sizing.

Invested by default. Position size depends on risk alone: a market-wide
turbulence scale times a per-stock volatility budget. No price-direction filter.
"""

import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    span = 20            # volatility window, market and stock
    market_level = 0.15  # market volatility above this cuts exposure
    stock_level = 0.30   # stock volatility above this gets a smaller position
    band = 0.25          # smallest change in target worth trading

    annual = math.sqrt(252)
    stock_vol = bars["close"].pct_change().ewm(span=span, min_periods=span).std() * annual
    mkt_vol = bars["mkt_close"].pct_change().ewm(span=span, min_periods=span).std() * annual

    market_scale = ((market_level / mkt_vol) ** 2).clip(upper=1.0)
    size = (stock_level / stock_vol).clip(upper=1.0)

    target = (market_scale * size).fillna(0.0).clip(0.0, 1.0).to_numpy()

    position = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target):
        if abs(want - held) >= band:
            held = want
        position[i] = held

    return pd.Series(position, index=bars.index)
