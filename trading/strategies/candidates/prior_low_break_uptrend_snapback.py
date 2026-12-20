"""prior_low_break_uptrend_snapback: In uptrends (close > 200d SMA), a close below the prior day's low that is also a 3-day-low close is a downside range break that tends to snap back.
Buy it; exit when close exceeds the prior day's close by rising above the prior high, or after 5 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    sma200 = close.rolling(200).mean()
    uptrend = close > sma200
    broke_low = close < low.shift(1)
    low3 = close <= close.rolling(3).min()
    entry = (uptrend & broke_low & low3).fillna(False).values
    exit_up = (close > high.shift(1)).fillna(False).values
    trend_ok = uptrend.fillna(False).values

    n = len(bars)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_up[i] or days >= 5 or not trend_ok[i]:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
