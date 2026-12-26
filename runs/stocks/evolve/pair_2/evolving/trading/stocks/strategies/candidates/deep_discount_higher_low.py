import numpy as np
import pandas as pd
import math

# Premise: recovery from a deep, months-long decline, not a short bounce inside an uptrend.
# Entry: far below the 1-year high (scaled by the stock's own volatility) and no longer
# making new lows. Size is set once at entry, so turnover and costs stay low.

HIGH_DAYS = 252
BASE_DAYS = 15        # recent window that must hold above the earlier low
PRIOR_DAYS = 63       # earlier window that contains the washout low
MAX_HOLD = 126
COOLDOWN = 21
MIN_DEPTH = 0.15
DEPTH_IN_VOLS = 0.7
RISK_BUDGET = 0.25


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    low = bars["low"]

    vol = close.pct_change().rolling(63, min_periods=63).std() * math.sqrt(252)
    high = close.rolling(HIGH_DAYS, min_periods=126).max()
    depth = 1.0 - close / high

    base_low = low.rolling(BASE_DAYS, min_periods=BASE_DAYS).min()
    prior_low = low.shift(BASE_DAYS).rolling(PRIOR_DAYS, min_periods=PRIOR_DAYS).min()

    deep = (depth > MIN_DEPTH) & (depth > DEPTH_IN_VOLS * vol)
    higher_low = base_low > prior_low
    turning = close > close.shift(5)
    entry = (deep & higher_low & turning).to_numpy()

    c = close.to_numpy(dtype=float)
    d = depth.to_numpy(dtype=float)
    v = vol.to_numpy(dtype=float)
    floor = prior_low.to_numpy(dtype=float)

    out = np.zeros(len(bars))
    size = 0.0
    stop = 0.0
    held = 0
    wait = 0

    for i in range(len(bars)):
        if size > 0.0:
            held += 1
            broken = c[i] < stop          # the base failed
            recovered = d[i] < 0.04       # the discount is gone
            if broken or recovered or held >= MAX_HOLD:
                size = 0.0
                wait = COOLDOWN if broken else 5
        elif wait > 0:
            wait -= 1
        elif entry[i] and v[i] > 0:
            size = min(1.0, RISK_BUDGET / v[i])
            stop = floor[i]
            held = 0
        out[i] = size

    return pd.Series(out, index=bars.index)
