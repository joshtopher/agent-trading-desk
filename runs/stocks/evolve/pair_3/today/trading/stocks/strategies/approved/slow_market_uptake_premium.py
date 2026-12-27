import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption from the rejected ideas: that a particular past price
    # pattern or market state says when to be in. Here every stock is always held,
    # and only the size changes, driven by a slow structural trait.
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change().clip(-0.25, 0.25)
    mret = mkt.pct_change()

    # Price delay: how much of the stock's link to the market comes from
    # market moves of earlier days rather than the same day.
    same = ret.rolling(252, min_periods=126).corr(mret) ** 2
    late = 0.0
    for lag in range(1, 5):
        c = ret.rolling(252, min_periods=126).corr(mret.shift(lag))
        late = late + c ** 2
    delay = late / (late + same)
    delay = delay.replace([np.inf, -np.inf], np.nan)
    delay = delay.rolling(21, min_periods=1).mean()
    tilt = ((delay - 0.03) / 0.17).clip(0.0, 1.0).fillna(0.3)

    base = 0.30 + 0.60 * tilt

    # Risk control: lighter for volatile names and in weak or turbulent markets.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.30 / vol).clip(0.35, 1.0).fillna(0.6)

    trend = mkt.rolling(200, min_periods=100).mean()
    weak = (mkt < trend)
    mvol = mret.rolling(21, min_periods=10).std() * np.sqrt(252)
    mkt_scale = (0.17 / mvol).clip(0.4, 1.0).fillna(0.8)
    mkt_scale = mkt_scale * np.where(weak, 0.65, 1.0)

    target = (base * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, t in enumerate(values):
        if abs(t - held) > 0.10:
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index)
