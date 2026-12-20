"""fifteen_day_low_uptrend_bounce: In uptrends (close > 200d SMA, 200d SMA rising), a close at a 15-day low is a deeper pullback that tends to bounce.
Buy it; exit on close above the 5d SMA or after 8 days, so exposure stays short and drawdown low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    low15 = close.rolling(15).min()
    uptrend = (close > sma200) & (sma200 > sma200.shift(20))
    entry = (uptrend & (close <= low15)).fillna(False).values
    exit_ = ((close > sma5) | ~(close > sma200 * 0.97)).fillna(True).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_[i] or days >= 8:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
