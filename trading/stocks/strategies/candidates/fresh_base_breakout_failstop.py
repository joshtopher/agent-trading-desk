"""Fresh base breakout with a failed-breakout stop.

The last few rejected ideas applied published cross-sectional return anomalies
to each stock as a timing signal. This one does not: it is an event on the
stock's own price path, with an exit that says when the event has failed.
"""
import numpy as np
import pandas as pd

LOOKBACK = 60      # closing-high window that defines the base ceiling
QUIET = 40         # sessions with no new high needed to call it a base
MAX_HOLD = 20      # sessions
FAIL_BAND = 0.03   # exit if close falls this far under the broken level


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Highest close of the prior LOOKBACK days, excluding today.
    ceiling = close.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK).max()
    new_high = close > ceiling

    # No new high on any of the previous QUIET days.
    prior_highs = (
        new_high.astype(float).shift(1).rolling(QUIET, min_periods=QUIET).sum()
    )
    # Require a full history of valid ceilings behind the quiet window.
    valid = ceiling.shift(QUIET).notna()
    entry = new_high & (prior_highs == 0) & valid

    c = close.to_numpy(dtype=float)
    level = ceiling.to_numpy(dtype=float)
    enter = entry.to_numpy(dtype=bool)
    position = np.zeros(len(c))

    holding = False
    stop = 0.0
    age = 0
    for i in range(len(c)):
        if holding:
            age += 1
            if age >= MAX_HOLD or c[i] < stop:
                holding = False
        elif enter[i]:
            holding = True
            stop = level[i] * (1.0 - FAIL_BAND)
            age = 0
        position[i] = 1.0 if holding else 0.0

    return pd.Series(position, index=bars.index)
