"""sharp_drop_fed_hike_calm_bounce: In uptrends (close > 200d SMA), a 3-day drop of 4%+ is a sharp flush that tends to bounce, unless Polymarket Fed hike odds are elevated or rising, when drops reflect policy fear.
Exit on a close above the prior high or after 5 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    sma200 = close.rolling(200).mean()
    ret3 = close.pct_change(3)

    hike = bars["sig_poly_fed_hike"].ffill().fillna(0.0)
    cut = bars["sig_poly_fed_cut"].ffill().fillna(0.0)
    hike_rise = hike - hike.shift(5)
    calm = (hike < 0.2) & (hike_rise <= 0.03) & (cut < 0.9)

    entry = ((close > sma200) & (ret3 < -0.04) & calm).fillna(False).values
    exit_up = (close > high.shift(1)).fillna(False).values
    c200 = (close > sma200).fillna(False).values

    n = len(close)
    out = np.zeros(n)
    holding = False
    age = 0
    for i in range(n):
        if holding:
            age += 1
            if exit_up[i] or age >= 5 or not c200[i]:
                holding = False
        if not holding and entry[i]:
            holding = True
            age = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=bars.index)
