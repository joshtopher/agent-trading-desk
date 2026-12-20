"""shock_day_low_uptrend_bounce: In uptrends (close > 200d SMA), a 5-day-low close that also falls on a down day larger than 1.5x the 20d average absolute return is a volatility-shock flush that tends to rebound.
Buy it; exit on close above the 3d SMA or after 5 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    sma200 = close.rolling(200).mean()
    sma3 = close.rolling(3).mean()
    low5 = close.rolling(5).min()
    avg_abs = ret.abs().rolling(20).mean()

    entry = (
        (close > sma200)
        & (close <= low5)
        & (ret < -1.5 * avg_abs)
    ).fillna(False).values
    exit_ok = (close > sma3).fillna(False).values
    up = (close > sma200).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_ok[i] or days >= 5 or not up[i]:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
