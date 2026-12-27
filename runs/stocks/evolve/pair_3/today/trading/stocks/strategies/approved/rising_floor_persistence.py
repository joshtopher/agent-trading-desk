import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    low = bars["low"]

    # How often the two-week floor sits above the previous two-week floor.
    # This counts the persistence of rising lows, not the size of the price move.
    floor = low.rolling(10, min_periods=10).min()
    prior = floor.shift(10)
    rising = (floor > prior).astype(float).where(prior.notna())
    share = rising.rolling(126, min_periods=63).mean()

    tilt = ((share - 0.35) / 0.35).clip(0.0, 1.0).fillna(0.5)
    size = 0.20 + 0.80 * tilt

    # Lighter in wild names.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    # Lighter when the market is below its long average.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    mkt_scale = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    target = (size * vol_scale * mkt_scale).clip(0.0, 1.0).to_numpy()

    # No-trade band: only move when the target has drifted enough.
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target):
        if np.isfinite(t) and abs(t - held) >= 0.12:
            held = float(t)
        out[i] = held

    return pd.Series(out, index=bars.index)
