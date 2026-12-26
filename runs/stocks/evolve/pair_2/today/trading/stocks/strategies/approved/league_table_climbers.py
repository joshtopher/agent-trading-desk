"""League table climbers (family: cross_sectional_momentum).

Assumption dropped from recent rejections: that a pattern in a stock's own
price (a rejected low, a steady climb, low beta) is enough of an edge to run a
narrow or passive book. Here the signal is how a stock's standing against its
peers is CHANGING, on top of broad exposure to all stocks.
"""
import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    returns = close.pct_change()

    # Smoothed place in the 6-month peer ranking, and its move over a quarter.
    place = bars["xs_rank_126"].rolling(21, min_periods=10).mean()
    climb = place - place.shift(63)

    # 0.5 is neutral; a rise of a third of the table gives full weight.
    tilt = (0.5 + 1.5 * climb).clip(0.0, 1.0).fillna(0.5)

    # Size each stock by its own recent risk.
    vol = returns.rolling(63, min_periods=20).std() * math.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    # Trim when the market is below its long-run average.
    market = bars["mkt_close"]
    long_mean = market.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(market < long_mean, 0.5, 1.0), index=bars.index)

    target = (size * regime * (0.15 + 0.85 * tilt)).fillna(0.0).clip(0.0, 1.0)

    # Only trade when the target has moved enough to be worth the cost.
    held = 0.0
    out = []
    for value in target.to_numpy():
        if abs(value - held) >= 0.12 or (value == 0.0 and held != 0.0):
            held = float(value)
        out.append(held)

    return pd.Series(out, index=bars.index, dtype=float)
