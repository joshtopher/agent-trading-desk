"""fed_odds_calm_bollinger_dip: In uptrends (close > 200d SMA), a close 1.8+ std below its 20d mean tends to snap back, unless Fed hike odds rose over the past 5 days (hawkish shock makes dips persist).
Buy when odds are stable or dovish; exit at the 20d mean or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    idx = bars.index
    sma200 = close.rolling(200).mean()
    mean20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    z = (close - mean20) / std20

    hike = bars["sig_poly_fed_hike"].astype(float).ffill()
    cut = bars["sig_poly_fed_cut"].astype(float).ffill()
    hike_chg = (hike - hike.shift(5)).fillna(0.0)
    cut_chg = (cut - cut.shift(5)).fillna(0.0)
    macro_ok = (hike_chg <= 0.02) & (cut_chg >= -0.05)

    entry = ((close > sma200) & (z < -1.8) & macro_ok).fillna(False).values
    exit_ = (close >= mean20).fillna(False).values

    out = np.zeros(len(idx))
    holding = False
    days = 0
    for i in range(len(idx)):
        if holding:
            days += 1
            if exit_[i] or days >= 6:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=idx)
