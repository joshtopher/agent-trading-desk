"""fed_calm_five_day_low_rebound: In uptrends (close > 200d SMA), a 5-day-low close is a pullback that bounces, but only when Fed hike odds are low and cut odds are not surging (no policy or growth scare).
Exit on close above the 5d SMA or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    low5 = close.rolling(5).min()

    hike = bars["sig_poly_fed_hike"]
    cut = bars["sig_poly_fed_cut"]
    cut_jump = cut - cut.shift(5)

    calm = (hike < 0.10) & (cut_jump < 0.10)
    entry = (close > sma200) & (close <= low5) & calm

    entry = entry.fillna(False).values
    exit_ok = (close > sma5).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_ok[i] or days >= 6:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
