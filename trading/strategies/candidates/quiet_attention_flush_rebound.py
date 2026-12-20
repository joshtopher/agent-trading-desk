"""quiet_attention_flush_rebound: In uptrends, a sharp 3-day drop (>1.5 sigma) with no rise in Wikipedia attention is a technical flush, not news, and tends to rebound.
Buy it; exit when close regains its 5d mean or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    views = bars["sig_wiki_views"]
    ret = close.pct_change()
    sigma = ret.rolling(60).std()
    ret3 = close.pct_change(3)
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    att = views.rolling(3).mean()
    att_base = views.rolling(60).median()

    quiet = att <= att_base
    flush = ret3 < -1.5 * sigma * np.sqrt(3)
    entry = (close > sma200) & flush & quiet

    out = np.zeros(len(bars))
    holding = False
    days = 0
    ent = entry.fillna(False).values
    exit_ok = (close > sma5).fillna(False).values
    for i in range(len(bars)):
        if holding:
            days += 1
            if exit_ok[i] or days >= 6:
                holding = False
        if not holding and ent[i]:
            holding = True
            days = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=bars.index)
