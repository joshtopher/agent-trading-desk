"""wide_range_down_bar_rebound: In uptrends (close > 200d SMA), a down bar whose true range exceeds 1.8x its 20d average is a climactic flush that tends to rebound.
Buy that close; exit on first close above the prior high, or after 5 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    open_ = bars["open"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    avg_tr = tr.rolling(20).mean().shift(1)
    sma200 = close.rolling(200).mean()

    entry = ((tr > 1.8 * avg_tr) & (close < open_) & (close < prev_close) & (close > sma200)).fillna(False).values
    c = close.values
    h = high.values
    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if c[i] > h[i - 1] or days >= 5:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
