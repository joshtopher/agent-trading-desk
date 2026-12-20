"""market_vol_peak_rolloff: After a market volatility spike (SPY 10d vol well above its 60d norm), a clear roll-off from the vol peak signals stress is fading. Buy uptrending stocks (close > 200d SMA) then, hold up to 15 days, exit if close drops below 10d low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()
    v10 = mret.rolling(10).std()
    v60 = mret.rolling(60).std()
    peak = v10.rolling(15).max()
    stressed = peak > 1.5 * v60
    rolling_off = v10 < 0.75 * peak
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    low10 = close.rolling(10).min().shift(1)
    entry = (stressed & rolling_off & (close > sma200) & (close > sma5)).fillna(False).values
    broke = (close < low10).fillna(False).values

    n = len(close)
    out = np.zeros(n)
    held = 0
    for i in range(n):
        if held > 0:
            held += 1
            if held > 15 or broke[i]:
                held = 0
        if held == 0 and entry[i]:
            held = 1
        out[i] = 1.0 if held > 0 else 0.0
    return pd.Series(out, index=bars.index)
