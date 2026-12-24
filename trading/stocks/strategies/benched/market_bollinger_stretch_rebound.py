"""market_bollinger_stretch_rebound: When SPY, above its 200d SMA, closes more than 2 std below its 20d mean, the market is stretched and tends to snap back. Buy stocks also above their 200d SMA; exit when SPY regains its 20d mean or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    sma200 = close.rolling(200).mean()
    mkt200 = mkt.rolling(200).mean()
    mkt_mean = mkt.rolling(20).mean()
    mkt_std = mkt.rolling(20).std()

    uptrend = (close > sma200) & (mkt > mkt200)
    stretched = mkt < (mkt_mean - 2.0 * mkt_std)
    entry = (uptrend & stretched).fillna(False).to_numpy()
    mkt_back = (mkt >= mkt_mean).fillna(False).to_numpy()
    trend_ok = uptrend.fillna(False).to_numpy()

    n = len(bars)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if mkt_back[i] or days >= 6 or not trend_ok[i]:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0

    return pd.Series(pos, index=bars.index)
