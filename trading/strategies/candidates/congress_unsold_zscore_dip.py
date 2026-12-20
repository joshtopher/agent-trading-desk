"""congress_unsold_zscore_dip: In uptrends (close > 200d SMA), a close 1.5+ std below its 20d mean that is also a 3-day low snaps back, unless House sales of the stock clearly exceed purchases (insiders leaving).
Exit at the 20d mean or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    m20 = close.rolling(20).mean()
    s20 = close.rolling(20).std()
    z = (close - m20) / s20
    low3 = close <= close.rolling(3).min()

    if "sig_congress_sells_30d" in bars.columns:
        sells = bars["sig_congress_sells_30d"].fillna(0.0)
    else:
        sells = pd.Series(0.0, index=bars.index)
    if "sig_congress_buys_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].fillna(0.0)
    else:
        buys = pd.Series(0.0, index=bars.index)
    veto = (sells - buys) >= 2

    entry = ((close > sma200) & (z < -1.5) & low3 & ~veto).fillna(False).values
    above = (close > m20).fillna(False).values

    n = len(bars)
    pos = np.zeros(n)
    held = 0
    inpos = False
    for i in range(n):
        if inpos:
            held += 1
            if above[i] or held >= 6:
                inpos = False
                held = 0
        if not inpos and entry[i]:
            inpos = True
            held = 0
        pos[i] = 1.0 if inpos else 0.0
    return pd.Series(pos, index=bars.index)
