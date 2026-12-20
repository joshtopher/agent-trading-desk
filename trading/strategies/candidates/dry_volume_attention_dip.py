"""dry_volume_attention_dip: In uptrends (close > 200d SMA), a 10d z-score below -1.5 on drying trading volume and non-elevated Wikipedia views means a quiet, newsless dip with sellers fading.
Buy it; exit on close above the 5d SMA or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    vol = bars["volume"].astype(float)
    views = bars["sig_wiki_views"].astype(float)

    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    m10 = close.rolling(10).mean()
    s10 = close.rolling(10).std()
    z = (close - m10) / s10.replace(0, np.nan)

    vol_dry = vol.rolling(3).mean() < 0.9 * vol.rolling(50).mean()
    views_calm = views.rolling(3).mean() <= views.rolling(60).median()

    entry = (close > sma200) & (z < -1.5) & vol_dry & views_calm
    entry = entry.fillna(False).values
    exit_ = (close > sma5).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_[i] or days >= 6:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
