import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Beta estimated only from days before the one being explained.
    cov = ret.rolling(120, min_periods=60).cov(mkt)
    var = mkt.rolling(120, min_periods=60).var()
    beta = (cov / var).shift(1)
    resid = ret - beta * mkt

    # Normal residual noise, measured before the 10-day gap window.
    noise = resid.rolling(60, min_periods=40).std().shift(10)
    noise = noise.where(noise > 1e-4)
    gap = resid.rolling(10).sum() / (noise * math.sqrt(10))
    worst_day = resid.rolling(10).min() / noise

    # Size: smaller for volatile stocks and turbulent markets.
    stock_vol = ret.rolling(20).std()
    mkt_vol = mkt.rolling(20).std()
    stock_scale = (0.02 / stock_vol).clip(upper=1.0)
    mkt_scale = (0.010 / mkt_vol).clip(upper=1.0)
    size = stock_scale * mkt_scale

    g = gap.to_numpy(dtype=float)
    w = worst_day.to_numpy(dtype=float)
    s = size.to_numpy(dtype=float)
    out = np.zeros(len(bars))

    holding = False
    held = 0
    level = 0.0
    for i in range(len(bars)):
        if not (np.isfinite(g[i]) and np.isfinite(w[i]) and np.isfinite(s[i])):
            holding = False
            level = 0.0
            continue

        if holding:
            held += 1
            # Leave when the gap has closed, time runs out, or real bad news hits.
            if g[i] > 0.5 or held >= 30 or w[i] < -4.5:
                holding = False
                level = 0.0
            else:
                target = round(s[i] * 4) / 4
                # Resize only on a clear change, to limit turnover.
                if abs(s[i] - level) > 0.25:
                    level = target
        elif g[i] < -0.7 and w[i] > -3.0:
            holding = True
            held = 0
            level = round(s[i] * 4) / 4

        out[i] = level if holding else 0.0

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
