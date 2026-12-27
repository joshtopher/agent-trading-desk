import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = np.log(close / close.shift(1))

    # Variance ratio: variance of 5-day returns against 5 times the daily variance.
    # Below 1 means daily moves partly cancel; above 1 means they compound.
    var_1 = ret.rolling(126, min_periods=80).var()
    var_5 = ret.rolling(5).sum().rolling(126, min_periods=80).var()
    ratio = var_5 / (5.0 * var_1.replace(0.0, np.nan))
    ratio = ratio.rolling(10, min_periods=1).mean()

    # Low ratio -> larger position. Neutral while history is short.
    score = (0.5 + 1.3 * (0.95 - ratio)).clip(0.0, 1.0).fillna(0.5)
    size = 0.30 + 0.70 * score

    # Scale down wild names.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252.0)
    vol_scale = (0.30 / vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.6)

    # Trim when the whole market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.65, 1.0), index=bars.index)

    target = (size * vol_scale * regime).clip(0.0, 1.0).fillna(0.3)

    # No-trade band to keep turnover and costs low (uses past values only).
    values = target.to_numpy(dtype=float)
    out = np.empty(len(values))
    held = 0.0
    for i, t in enumerate(values):
        if i == 0 or abs(t - held) > 0.12:
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
