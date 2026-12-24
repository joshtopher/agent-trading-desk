"""wiki_attention_spike_dip_rebound: In uptrends (close > 200d SMA), a Wikipedia page-view spike (>1.5x 60d median) while price sits below its 10d mean marks panic attention at a dip, which tends to fade.
Buy it; exit on close above the 5d SMA or after 6 days."""

import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma10 = close.rolling(10).mean()
    sma5 = close.rolling(5).mean()
    views = bars["sig_wiki_views"] if "sig_wiki_views" in bars.columns else pd.Series(np.nan, index=bars.index)
    med60 = views.rolling(60, min_periods=30).median()
    spike = views.rolling(3, min_periods=1).max() > 1.5 * med60
    ret1 = close.pct_change()

    entry = (close > sma200) & (close < sma10) & (ret1 < 0) & spike
    exit_ = close > sma5

    entry_v = entry.fillna(False).values
    exit_v = exit_.fillna(False).values
    pos = np.zeros(len(bars))
    holding = False
    days = 0
    for i in range(len(bars)):
        if holding:
            days += 1
            if exit_v[i] or days >= 6:
                holding = False
        if not holding and entry_v[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
