import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: that a price event or date tells when to enter from flat.
    # Every stock is always held; only its size changes.
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()
    log_c = np.log(close)

    # Stock return relative to the market
    rel = log_c - np.log(mkt)
    daily_rel = rel.diff()

    # Relative return over the 21 days that followed this point 1, 2 and 3 years ago.
    # All shifts are positive (252*k - 21 >= 231), so only past rows are read.
    past = pd.concat(
        [rel.shift(252 * k - 21) - rel.shift(252 * k) for k in (1, 2, 3)], axis=1
    )
    count = past.count(axis=1)
    mean_season = past.mean(axis=1)

    # Scale by typical 21-day relative noise; fewer years of evidence count for less
    noise = daily_rel.rolling(252, min_periods=126).std() * np.sqrt(21)
    score = mean_season / noise.replace(0.0, np.nan) * np.sqrt(count)
    score = score.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    tilt = np.tanh(score)
    base = 0.55 + 0.40 * tilt

    # Smaller positions in volatile names
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(lower=0.35, upper=1.0).fillna(0.6)

    # Modest trim when the market is below its long average, to limit deep falls
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.65, 1.0), index=bars.index)

    target = (base * vol_scale * regime).clip(0.0, 1.0)

    # No-trade band to limit costs
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if np.isfinite(v) and abs(v - held) >= 0.12:
            held = round(float(v), 2)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
