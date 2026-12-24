"""newsless_bollinger_dip_snapback: In uptrends (close > 200d SMA), a close 2+ std below its 20d mean with no Wikipedia attention surge is a technical dip, not news, so it snaps back.
Buy it, exit at the 20d mean or after 6 days; skip dips where 3d views exceed 1.3x the 60d median."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    mean20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    views = bars["sig_wiki_views"]
    v3 = views.rolling(3, min_periods=2).mean()
    v60 = views.rolling(60, min_periods=30).median()
    quiet = (v3 <= 1.3 * v60).fillna(False)

    entry = ((close > sma200) & (close < mean20 - 2.0 * std20) & quiet).fillna(False).values
    exit_ = (close >= mean20).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_[i] or days >= 6:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
