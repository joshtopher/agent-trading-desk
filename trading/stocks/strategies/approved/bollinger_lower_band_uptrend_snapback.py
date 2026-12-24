"""bollinger_lower_band_uptrend_snapback: In uptrends (close > 200d SMA), a close more than 2 standard deviations below its 20d mean is a statistically stretched dip that tends to revert.
Buy it, exit when close returns to the 20d mean or after 6 days; short holds keep exposure and drawdown low."""

import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    z = (close - ma20) / sd20
    sma200 = close.rolling(200).mean()
    uptrend = close > sma200

    zv = z.values
    up = uptrend.values
    n = len(close)
    pos = np.zeros(n)
    holding = False
    age = 0
    for i in range(n):
        if np.isnan(zv[i]):
            holding = False
            age = 0
            continue
        if holding:
            age += 1
            if zv[i] >= 0 or age >= 6:
                holding = False
                age = 0
        if not holding and up[i] and zv[i] < -2.0:
            holding = True
            age = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
