"""momentum_stock_seven_day_low: Stocks with positive 12-month return and a close above the 200d SMA keep their momentum, so a 7-day-low close is a brief pause within it.
Buy it; exit on a close above the 3d SMA or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma200 = close.rolling(200).mean()
    sma3 = close.rolling(3).mean()
    ret252 = close / close.shift(252) - 1.0
    low7 = close.rolling(7).min()

    entry = (close > sma200) & (ret252 > 0) & (close <= low7)
    entry = entry.fillna(False).values
    exit_ok = (close > sma3).fillna(False).values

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
