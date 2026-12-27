import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"].astype(float)
    ret = close.pct_change()

    # Share of recent volume traded on up days. Each day's volume is capped
    # relative to its trailing median so one news day cannot dominate.
    typical = volume.rolling(63, min_periods=40).median()
    capped = np.minimum(volume, 3.0 * typical)
    up = capped.where(ret > 0, 0.0)
    moved = capped.where(ret != 0, 0.0)
    up_share = up.rolling(63, min_periods=63).sum() / moved.rolling(63, min_periods=63).sum()

    # Distribution day: a drop large for this stock, on unusually heavy volume.
    daily_vol = ret.rolling(63, min_periods=40).std().shift(1)
    heavy = volume > 2.0 * typical.shift(1)
    dump = (ret < -2.0 * daily_vol) & heavy
    recent_dump = dump.astype(float).rolling(15, min_periods=1).max() > 0

    # Hysteresis: a high bar to enter, a lower one to leave.
    held = np.zeros(len(bars))
    state = 0.0
    shares = up_share.to_numpy()
    dumped = recent_dump.to_numpy()
    for i in range(len(bars)):
        s = shares[i]
        if np.isnan(s) or dumped[i]:
            state = 0.0
        elif s > 0.53:
            state = 1.0
        elif s < 0.48:
            state = 0.0
        held[i] = state

    # Risk sizing in coarse steps, to avoid paying costs on small changes.
    ann_vol = ret.rolling(63, min_periods=40).std() * math.sqrt(252)
    size = (0.22 / ann_vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    # Halve exposure when the market is below its long trend (1% band).
    trend = bars["mkt_close"] / bars["mkt_close"].rolling(200, min_periods=100).mean()
    regime = pd.Series(np.nan, index=bars.index)
    regime[trend > 1.01] = 1.0
    regime[trend < 0.99] = 0.5
    regime = regime.ffill().fillna(1.0)

    signal = pd.Series(held, index=bars.index) * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
