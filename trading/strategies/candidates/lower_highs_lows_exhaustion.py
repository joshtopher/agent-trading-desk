"""lower_highs_lows_exhaustion: In uptrends (close > 200d SMA), three straight days of both lower highs and lower lows is an orderly, persistent sell-off that tends to exhaust and snap back.
Buy that close; exit when close exceeds the prior day's high or after 5 days, keeping exposure and drawdown low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pandas.DataFrame = None) -> pandas.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    sma200 = close.rolling(200).mean()
    lh = high < high.shift(1)
    ll = low < low.shift(1)
    both = lh & ll
    streak3 = both & both.shift(1, fill_value=False) & both.shift(2, fill_value=False)
    entry = (streak3 & (close > sma200)).fillna(False).values
    exit_up = (close > high.shift(1)).fillna(False).values
    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_up[i] or days >= 5:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=close.index)
