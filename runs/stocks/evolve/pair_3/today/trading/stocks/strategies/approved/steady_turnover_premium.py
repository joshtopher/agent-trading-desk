import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no price event or entry timing. Only how evenly the stock is traded.
    close = bars["close"]
    logv = np.log(bars["volume"].where(bars["volume"] > 0))

    # Day-to-day burstiness of volume, with the slow trend in volume removed
    surprise = logv - logv.rolling(21, min_periods=10).mean()
    # Clip so a single index-rebalance or news day cannot dominate the estimate
    surprise = surprise.clip(-1.2, 1.2)
    burst = surprise.rolling(126, min_periods=63).std()

    # Steady compared with a typical stock (fixed scale)
    level = ((0.46 - burst) / 0.20).clip(0.0, 1.0)
    # Steady compared with this stock's own past two years
    usual = burst.rolling(504, min_periods=126).median()
    own = ((1.18 - burst / usual) / 0.36).clip(0.0, 1.0)

    score = (0.6 * level.fillna(0.5) + 0.4 * own.fillna(0.5)).clip(0.0, 1.0)
    target = 0.20 + 0.75 * score

    # Risk control: lighter in wild names and when the market is below trend
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    vol_scale = (0.30 / vol).clip(0.35, 1.0).fillna(0.6)

    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_scale = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    raw = (target * vol_scale * mkt_scale).clip(0.0, 1.0)

    # No-trade band to keep costs low
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if np.isfinite(v) and abs(v - held) >= 0.10:
            held = float(v)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
