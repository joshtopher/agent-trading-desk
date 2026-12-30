"""bollinger_snapback_no_trend_gate: a close more than 2 standard deviations below its 20d mean
is a statistically stretched dip that tends to revert.
Buy it, exit when close returns to the 20d mean or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    zv = ((close - ma20) / sd20).values

    pos = np.zeros(len(close))
    holding = False
    age = 0
    for i in range(len(close)):
        if np.isnan(zv[i]):
            holding = False
            age = 0
            continue
        if holding:
            age += 1
            if zv[i] >= 0 or age >= 6:
                holding = False
                age = 0
        if not holding and zv[i] < -2.0:
            holding = True
            age = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
