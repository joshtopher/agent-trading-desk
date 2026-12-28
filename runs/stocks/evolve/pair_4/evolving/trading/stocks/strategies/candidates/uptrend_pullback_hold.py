import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # The stock's own long trend
    sma_long = close.rolling(200, min_periods=120).mean()
    uptrend = (close > sma_long) & (sma_long > sma_long.shift(20))

    # Pullback size measured in the stock's own usual swings
    daily_vol = ret.rolling(60, min_periods=40).std()
    move_3 = close / close.shift(3) - 1.0
    stretch = move_3 / (daily_vol * np.sqrt(3.0))

    sma_short = close.rolling(5, min_periods=5).mean()

    # Weak market: take smaller positions
    mkt = bars["mkt_close"]
    mkt_long = mkt.rolling(200, min_periods=120).mean()
    weak_mkt = mkt < mkt_long

    # Jumpy stocks get less size
    ann_vol = daily_vol * np.sqrt(252.0)
    vol_scale = (0.30 / ann_vol).clip(upper=1.0)

    up = uptrend.to_numpy()
    st = stretch.to_numpy()
    above_short = (close > sma_short).to_numpy()
    weak = weak_mkt.to_numpy()
    scale = vol_scale.to_numpy()
    px = close.to_numpy()

    out = np.zeros(len(bars))
    in_dip = False
    days = 0
    size = 0.0
    core = 0.0

    for i in range(len(bars)):
        s = scale[i]
        if np.isnan(s):
            continue

        # Core holding: only changes on a material move, to limit turnover
        target_core = 0.25 * s if up[i] else 0.0
        if weak[i]:
            target_core *= 0.5
        if target_core == 0.0 or abs(target_core - core) > 0.06:
            core = target_core

        if in_dip:
            days += 1
            # Exit on a bounce above the 5-day average, or give up after 10 days
            if (above_short[i] and days >= 2) or days >= 10:
                in_dip = False
        elif up[i] and st[i] <= -1.25 and px[i] > 0:
            in_dip = True
            days = 0
            # Size is fixed at entry so it does not churn while held
            size = max(0.4, s)
            if weak[i]:
                size *= 0.5

        out[i] = max(size, core) if in_dip else core

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
