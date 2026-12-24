"""stochastic_washout_uptrend: In uptrends (50d SMA > 200d SMA, close > 200d SMA), a 14-day stochastic %K below 10 means the close sits at the bottom of its recent range, a washout that tends to rebound.
Buy it, exit once %K recovers above 50 or after 8 days, keeping exposure short and drawdown low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    hh = high.rolling(14).max()
    ll = low.rolling(14).min()
    rng = (hh - ll).replace(0, np.nan)
    k = 100.0 * (close - ll) / rng

    sma200 = close.rolling(200).mean()
    sma50 = close.rolling(50).mean()
    uptrend = ((close > sma200) & (sma50 > sma200)).fillna(False).values

    kv = k.values
    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if (not np.isnan(kv[i]) and kv[i] > 50) or days >= 8:
                holding = False
        if not holding:
            if uptrend[i] and not np.isnan(kv[i]) and kv[i] < 10:
                holding = True
                days = 0
        pos[i] = 1.0 if holding else 0.0

    return pd.Series(pos, index=bars.index)
