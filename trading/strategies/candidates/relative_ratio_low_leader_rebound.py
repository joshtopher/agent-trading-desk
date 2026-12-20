"""relative_ratio_low_leader_rebound: In uptrends (close > 200d SMA, SPY > its 200d SMA), a stock whose price ratio to SPY hits a 10-day low is temporarily out of favor and tends to mean-revert versus the market.
Buy it; exit when the ratio recovers above its 5d mean or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ratio = close / mkt
    trend = close > close.rolling(200).mean()
    mtrend = mkt > mkt.rolling(200).mean()
    low10 = ratio <= ratio.rolling(10).min()
    # needs a real relative decline, not a flat ratio
    fell = ratio < ratio.shift(5) * 0.99
    entry = (trend & mtrend & low10 & fell).fillna(False).values
    recover = (ratio > ratio.rolling(5).mean()).fillna(False).values

    n = len(bars)
    pos = np.zeros(n)
    held = 0
    inpos = False
    for i in range(n):
        if inpos:
            held += 1
            if recover[i] or held >= 6:
                inpos = False
        if not inpos and entry[i]:
            inpos = True
            held = 0
        pos[i] = 1.0 if inpos else 0.0
    return pd.Series(pos, index=bars.index)
