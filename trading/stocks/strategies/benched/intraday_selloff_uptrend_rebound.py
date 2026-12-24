"""intraday_selloff_uptrend_rebound: In uptrends (close > 200d SMA), a day whose open-to-close return is below -1.5x its 60d intraday sigma is a one-session liquidation that tends to partly reverse.
Buy that close; exit on a close above the prior close or after 4 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    opn = bars["open"]
    intraday = close / opn - 1.0
    sigma = intraday.rolling(60).std()
    sma200 = close.rolling(200).mean()
    entry = ((intraday < -1.5 * sigma) & (close > sma200)).fillna(False).values
    c = close.values
    n = len(c)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if c[i] > c[i - 1] or days >= 4:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
