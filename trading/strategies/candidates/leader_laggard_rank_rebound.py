"""leader_laggard_rank_rebound: Long-term leaders (6-month rank >= 0.7) that lag peers over the last month (21d rank <= 0.3) in an uptrend are usually resting, not broken.
Buy them; exit when the 21d rank recovers to 0.5 or after 8 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    r21 = bars["xs_rank_21"]
    r126 = bars["xs_rank_126"]

    entry = ((r126 >= 0.7) & (r21 <= 0.3) & (close > sma200)).fillna(False).values
    recovered = (r21 >= 0.5).fillna(False).values
    below = (close < sma200).fillna(False).values

    n = len(bars)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if recovered[i] or below[i] or days >= 8:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
