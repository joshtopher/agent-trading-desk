"""fed_calm_two_day_flush_bounce: In uptrends (close > 200d SMA), a 2-day drop over 2% that closes at a 4-day low is a flush that tends to bounce within days. Skip it when Polymarket Fed hike odds are above 30% or rising fast; missing odds count as neutral."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    up = close > sma200
    ret2 = close.pct_change(2)
    low4 = close <= close.rolling(4).min()
    hike = bars["sig_poly_fed_hike"]
    cut = bars["sig_poly_fed_cut"]
    hike_chg = hike - hike.shift(5)
    bad = (hike > 0.30) | (hike_chg > 0.10)
    bad = bad.fillna(False)
    # reads cut odds too: skip if cut odds collapsed (policy shock)
    cut_chg = cut - cut.shift(5)
    bad = bad | (cut_chg < -0.25).fillna(False)

    entry = (up & low4 & (ret2 < -0.02) & ~bad).fillna(False).values
    up_close = (close.diff() > 0).values
    upv = up.fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    holding = 0
    for i in range(n):
        if holding > 0:
            holding += 1
            if up_close[i] or holding > 4 or not upv[i]:
                holding = 0
        if holding == 0 and entry[i]:
            holding = 1
        pos[i] = 1.0 if holding > 0 else 0.0
    return pd.Series(pos, index=bars.index)
