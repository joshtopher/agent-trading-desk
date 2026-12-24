"""quiet_drawdown_turn_up_bounce: In uptrends (close > 200d SMA), a 6%+ drop from the 20d high with no Wikipedia attention surge is a technical pullback, not news. Buy the first up close, exit above the 5d SMA or after 8 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    c = bars["close"]
    v = bars["sig_wiki_views"]
    sma200 = c.rolling(200).mean()
    sma5 = c.rolling(5).mean()
    dd = c / c.rolling(20).max() - 1.0
    att = v.rolling(5).mean() / v.rolling(60).median()
    deep = (dd.rolling(3).min() <= -0.06)
    entry = (
        (c > sma200) & deep & (c > c.shift(1)) & (c < sma5)
        & (att < 1.2) & att.notna()
    ).fillna(False).values

    cv = c.values
    s5 = sma5.values
    out = np.zeros(len(c))
    hold = 0
    for i in range(len(c)):
        if hold > 0:
            hold += 1
            if hold > 8 or (not np.isnan(s5[i]) and cv[i] > s5[i]):
                hold = 0
        if hold == 0 and entry[i]:
            hold = 1
        out[i] = 1.0 if hold > 0 else 0.0
    return pd.Series(out, index=bars.index)
