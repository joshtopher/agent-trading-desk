import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    logp = np.log(close)
    daily = logp.diff()

    # Stock's own noise level, trailing only
    noise = daily.rolling(252, min_periods=40).std()

    # Two adjacent quarters: their sum is the trend, their difference the curvature
    recent = logp - logp.shift(63)
    earlier = logp.shift(63) - logp.shift(126)
    scale = (noise * math.sqrt(126)).replace(0.0, np.nan)
    trend = ((recent + earlier) / scale).rolling(10, min_periods=1).mean()
    accel = ((recent - earlier) / scale).rolling(10, min_periods=1).mean()

    trend_part = np.tanh(trend.fillna(0.0))
    accel_part = np.tanh(accel.fillna(0.0))

    # Speeding up is penalised most when the stock is already rising
    rising = trend_part.clip(lower=0.0)
    blowoff = rising * accel_part.clip(lower=0.0)

    raw = 0.55 + 0.22 * trend_part - 0.15 * accel_part - 0.25 * blowoff
    raw = raw.clip(0.15, 0.9)

    # Lighter in wild names
    short_vol = daily.rolling(42, min_periods=20).std() * math.sqrt(252)
    vol_scale = (0.26 / short_vol).clip(upper=1.0).fillna(0.6)

    # Lighter when the whole market is below its long average
    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    mkt_scale = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (raw * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs
    held = 0.0
    out = np.zeros(len(target))
    for i, value in enumerate(target.to_numpy()):
        if abs(value - held) >= 0.08:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index)
