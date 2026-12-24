"""wiki_attention_confirmed_breakout: In uptrends (close > 200d SMA), a 20-day-high close backed by rising Wikipedia attention (5d avg views > 1.2x 60d median) shows new investor interest feeding a breakout.
Hold up to 10 days; exit early if close falls below the 10d SMA."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    views = bars["sig_wiki_views"] if "sig_wiki_views" in bars.columns else pd.Series(np.nan, index=bars.index)

    sma200 = close.rolling(200).mean()
    sma10 = close.rolling(10).mean()
    high20 = close.rolling(20).max()
    att = views.rolling(5, min_periods=3).mean() / views.rolling(60, min_periods=30).median()

    entry = (close > sma200) & (close >= high20) & (att > 1.2)
    entry = entry.fillna(False).values
    below = (close < sma10).fillna(False).values

    n = len(close)
    out = np.zeros(n)
    held = 0
    for i in range(n):
        if held > 0:
            held += 1
            if held > 10 or below[i]:
                held = 0
            else:
                out[i] = 1.0
                continue
        if entry[i]:
            held = 1
            out[i] = 1.0
    return pd.Series(out, index=bars.index)
