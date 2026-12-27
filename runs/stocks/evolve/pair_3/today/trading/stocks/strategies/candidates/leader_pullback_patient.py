import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    daily_vol = close.pct_change().rolling(63, min_periods=40).std()
    trend = close.rolling(200, min_periods=150).mean()
    recent_high = close.rolling(10, min_periods=10).max()
    target_high = close.rolling(20, min_periods=20).max()

    # pullback from the 10-day high, measured in units of the stock's own daily volatility
    depth = (close / recent_high - 1.0) / daily_vol
    leader = bars["xs_rank_126"] >= 0.5
    entry = (depth <= -2.5) & (close > trend) & leader

    mkt_up = mkt > mkt.rolling(200, min_periods=150).mean()
    # size is set once at entry, so there is no daily resizing cost
    size = (0.018 / daily_vol).clip(upper=1.0) * np.where(mkt_up, 1.0, 0.35)

    out = np.zeros(len(bars))
    pos = 0.0
    held = 0
    c = close.to_numpy()
    tr = trend.to_numpy()
    th = target_high.to_numpy()
    en = entry.to_numpy()
    sz = size.to_numpy()

    for i in range(len(bars)):
        if pos > 0.0:
            held += 1
            recovered = c[i] >= th[i]
            broken = c[i] < 0.92 * tr[i]
            if recovered or broken or held >= 40:
                pos = 0.0
        elif en[i] and np.isfinite(sz[i]):
            pos = float(sz[i])
            held = 0
        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
