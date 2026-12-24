"""failed_breakdown_spring: In uptrends (close > 200d SMA), a day that pierces the prior 20-day low but closes back above it is a failed breakdown that traps sellers.
Buy that close; exit when close tops the 10d SMA or after 5 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    low = bars["low"]
    sma200 = close.rolling(200).mean()
    sma10 = close.rolling(10).mean()
    prior_low = low.shift(1).rolling(20).min()

    entry = (
        (low < prior_low)
        & (close > prior_low)
        & (close > sma200)
    ).fillna(False).to_numpy()
    exit_ = (close > sma10).fillna(False).to_numpy()

    n = len(bars)
    pos = np.zeros(n)
    held = 0
    for i in range(n):
        if held > 0:
            held += 1
            if exit_[i] or held > 5:
                held = 0
            else:
                pos[i] = 1.0
        if held == 0 and entry[i]:
            held = 1
            pos[i] = 1.0
    return pd.Series(pos, index=bars.index)
