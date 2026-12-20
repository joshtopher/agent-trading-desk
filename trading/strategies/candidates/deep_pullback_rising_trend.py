"""deep_pullback_rising_trend: In a rising 200d trend, a 7-15% drawdown from the 60d high is a correction inside a bull trend, not a break. Buy once it turns up (close > prior close), exit within 2% of the high, on a close below the 200d SMA, or after 20 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma200 = close.rolling(200).mean()
    rising = sma200 > sma200.shift(20)
    high60 = close.rolling(60).max()
    dd = close / high60 - 1.0
    up = close > close.shift(1)

    entry = (
        (close > sma200) & rising & (dd <= -0.07) & (dd >= -0.15) & up
    ).fillna(False).values
    dd_v = dd.values
    below = (close < sma200).fillna(True).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if (not np.isnan(dd_v[i]) and dd_v[i] > -0.02) or below[i] or days >= 20:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
