"""rising_50d_support_retest: In healthy uptrends (50d SMA rising, above 200d SMA), a first retest of the 50d SMA after a stretch above it is trend support being tested, and it tends to hold.
Buy the retest; exit after a 5-day bounce high, a close 3% under the 50d SMA, or a 15-day time stop."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rising = sma50 > sma50.shift(10)
    trend = (sma50 > sma200) & rising

    # was clearly extended above the 50d SMA within the last 30 days (>6%)
    ext = (close / sma50 - 1.0).rolling(30).max().shift(1) > 0.06
    near = (close / sma50 - 1.0).abs() < 0.01
    entry = (trend & ext & near).fillna(False).values

    hi5 = close.rolling(5).max().shift(1).values
    c = close.values
    s50 = sma50.values
    n = len(close)
    pos = np.zeros(n)
    holding = False
    age = 0
    for i in range(n):
        if holding:
            age += 1
            broke = c[i] < s50[i] * 0.97
            bounce = (not np.isnan(hi5[i])) and c[i] > hi5[i]
            if broke or bounce or age >= 15:
                holding = False
        if not holding and entry[i]:
            holding = True
            age = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
