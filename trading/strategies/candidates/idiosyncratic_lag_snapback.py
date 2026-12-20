"""idiosyncratic_lag_snapback: In uptrends (close > 200d SMA), a stock whose 5d return trails SPY's by more than 1.5 sigma (own 60d scale) is a stock-specific overreaction, not a market move.
Buy it; exit once the gap to SPY closes or after 5 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    sma200 = close.rolling(200).mean()
    rel = close.pct_change(5) - mkt.pct_change(5)
    sigma = rel.rolling(60).std()
    z = rel / sigma
    uptrend = close > sma200

    zv = z.values
    up = uptrend.values
    n = len(close)
    out = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            zi = zv[i]
            if days >= 5 or (not np.isnan(zi) and zi >= 0) or not up[i]:
                holding = False
                days = 0
        if not holding:
            zi = zv[i]
            if up[i] and not np.isnan(zi) and zi < -1.5:
                holding = True
                days = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=bars.index)
