import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: a selective price pattern with little exposure can pay.
    # Here the book stays invested and volume alone (not direction) sets the tilt.
    close = bars["close"]
    volume = bars["volume"].astype(float)
    ret = close.pct_change()

    vol = ret.rolling(60, min_periods=20).std()
    prior_vol = vol.shift(1)

    # Thresholds come only from the 49 sessions before the current one.
    past = volume.shift(1).rolling(49, min_periods=30)
    high_cut = past.quantile(0.9)
    low_cut = past.quantile(0.1)

    # Large moves are news, not mere visibility, so they are left out.
    modest = ret.abs() < 2.0 * prior_vol
    busy = ((volume > high_cut) & modest).astype(float)
    thin = (volume < low_cut).astype(float)

    balance = (busy - thin).rolling(20, min_periods=10).sum()
    # -2 net days or worse gives no tilt, +3 or better gives the full tilt.
    tilt = ((balance + 2.0) / 5.0).clip(0.0, 1.0)

    # Equal-risk sizing: calm stocks get a full slot, wild ones less.
    risk = (0.018 / vol).clip(upper=1.0)

    mkt = bars["mkt_close"]
    slow = mkt.rolling(200, min_periods=60).mean()
    regime = pd.Series(np.where(mkt < slow, 0.45, 1.0), index=bars.index)

    target = (0.25 + 0.75 * tilt) * risk * regime

    # Coarse steps with a hold band keep turnover, and so costs, low.
    values = target.to_numpy(dtype=float)
    out = np.zeros(len(values))
    held = 0.0
    for i, x in enumerate(values):
        if np.isnan(x):
            held = 0.0
        elif abs(x - held) >= 0.15:
            held = round(x * 10.0) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
