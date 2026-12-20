"""gap_up_volume_drift: A big gap up on heavy volume that closes above its open signals institutional demand (news/earnings), and the drift tends to persist for days.
Buy that close, hold up to 10 days, exit early if close falls below the gap day's low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    open_ = bars["open"]
    low = bars["low"]
    vol = bars["volume"]

    prev_close = close.shift(1)
    gap = open_ / prev_close - 1.0
    daily_vol = close.pct_change().rolling(60).std().shift(1)
    vol_ratio = vol / vol.rolling(50).mean().shift(1)

    trigger = (
        (gap > 1.5 * daily_vol)
        & (gap > 0.01)
        & (close > open_)
        & (close > prev_close)
        & (vol_ratio > 1.5)
    ).fillna(False).to_numpy()

    c = close.to_numpy()
    lo = low.to_numpy()
    n = len(bars)
    pos = np.zeros(n)
    holding = False
    age = 0
    stop = 0.0
    for i in range(n):
        if holding:
            age += 1
            if c[i] < stop or age >= 10:
                holding = False
            else:
                pos[i] = 1.0
        if not holding and trigger[i]:
            holding = True
            age = 0
            stop = lo[i]
            pos[i] = 1.0
    return pd.Series(pos, index=bars.index)
