"""market_five_day_low_fed_calm_rebound: When SPY, above its 200d SMA, closes at a 5-day low, the market pullback tends to bounce, unless Polymarket Fed hike odds are jumping (policy shock). Buy stocks above their 200d SMA; exit when SPY closes above its 3d SMA or after 5 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    spy = bars["mkt_close"]
    sma200 = close.rolling(200).mean()
    spy200 = spy.rolling(200).mean()
    spy_low5 = spy <= spy.rolling(5).min()
    spy_sma3 = spy.rolling(3).mean()

    if "sig_poly_fed_hike" in bars.columns:
        hike = bars["sig_poly_fed_hike"]
        hike_jump = (hike - hike.shift(5)) > 0.05
        hike_high = hike > 0.5
        blocked = (hike_jump | hike_high).fillna(False)
    else:
        blocked = pd.Series(False, index=bars.index)
    if "sig_poly_fed_cut" in bars.columns:
        cut = bars["sig_poly_fed_cut"]
        cut_crash = ((cut.shift(5) - cut) > 0.15).fillna(False)
        blocked = blocked | cut_crash

    entry = (spy_low5 & (spy > spy200) & (close > sma200) & ~blocked).fillna(False).values
    exit_ = (spy > spy_sma3).fillna(False).values
    trend_ok = (close > sma200).fillna(False).values

    out = np.zeros(len(bars))
    holding = False
    days = 0
    for i in range(len(bars)):
        if holding:
            days += 1
            if exit_[i] or days >= 5 or not trend_ok[i]:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=bars.index)
