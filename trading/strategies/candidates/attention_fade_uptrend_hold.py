"""attention_fade_uptrend_hold: After a Wikipedia attention spike (5d avg views >1.5x 60d median) has cooled back to normal while the stock holds above its 50d and 200d SMAs, the news shock is digested and the trend resumes.
Hold up to 15 days; exit on a close below the 50d SMA."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    idx = bars.index
    if "sig_wiki_views" not in bars.columns:
        return pd.Series(0.0, index=idx)
    v = bars["sig_wiki_views"].astype(float)

    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    med60 = v.rolling(60, min_periods=40).median()
    v5 = v.rolling(5, min_periods=3).mean()
    ratio5 = v5 / med60
    spike_recent = ratio5.rolling(10, min_periods=5).max() > 1.5
    cooled = (v5 / med60) < 1.15

    uptrend = (close > sma200) & (close > sma50)
    entry = (spike_recent & cooled & uptrend).fillna(False).values
    below50 = (close < sma50).fillna(True).values
    trend_ok = (close > sma200).fillna(False).values

    out = np.zeros(len(idx))
    holding = 0
    for i in range(len(idx)):
        if holding > 0:
            holding += 1
            if below50[i] or (not trend_ok[i]) or holding > 15:
                holding = 0
        elif entry[i]:
            holding = 1
        out[i] = 1.0 if holding > 0 else 0.0
    return pd.Series(out, index=idx)
