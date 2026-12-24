"""monthly_loser_uptrend_reversal: In uptrends (close > 200d SMA), a stock ranking in the bottom 20% of peers over 21 days is a short-term loser that tends to mean-revert (1-month reversal effect).
Buy it after a down close; exit on close above the 5d SMA or after 8 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    rank21 = bars["xs_rank_21"]

    uptrend = close > sma200
    loser = rank21 <= 0.2
    down = close < close.shift(1)
    entry = (uptrend & loser & down).fillna(False).values
    exit_ = (close > sma5).fillna(False).values
    up = uptrend.fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_[i] or days >= 8 or not up[i]:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
