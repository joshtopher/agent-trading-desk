import numpy as np
import pandas as pd
import math


def _ratchet(close, atr, k):
    """1.0 while the ratcheting stop says the trend is up, else 0.0 (causal)."""
    out = np.zeros(len(close))
    long_ = True
    stop = np.nan
    for i in range(len(close)):
        c, a = close[i], atr[i]
        if not (np.isfinite(c) and np.isfinite(a)):
            out[i] = 1.0 if long_ else 0.0
            continue
        if not np.isfinite(stop):
            stop = c - k * a
        if long_:
            if c < stop:
                long_ = False
                stop = c + k * a
            else:
                stop = max(stop, c - k * a)
        else:
            if c > stop:
                long_ = True
                stop = c - k * a
            else:
                stop = min(stop, c + k * a)
        out[i] = 1.0 if long_ else 0.0
    return out


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev = close.shift(1)
    true_range = pd.concat(
        [bars["high"] - bars["low"],
         (bars["high"] - prev).abs(),
         (bars["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(42, min_periods=21).mean()

    c = close.to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    widths = (3.5, 5.0, 7.0, 9.0)
    trend = sum(_ratchet(c, a, k) for k in widths) / len(widths)
    trend = pd.Series(trend, index=bars.index)

    # stock risk: smaller positions in wilder names
    vol = close.pct_change().rolling(63, min_periods=21).std() * math.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0).fillna(0.5)

    # market risk: scale down smoothly when SPY is below its long average or turbulent
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    above = (mkt > mkt_avg).astype(float).rolling(10, min_periods=1).mean()
    mkt_vol = mkt.pct_change().rolling(21, min_periods=10).std() * math.sqrt(252)
    calm = (0.16 / mkt_vol).clip(upper=1.0).fillna(1.0)
    market = (0.6 + 0.4 * above) * (0.5 + 0.5 * calm)

    raw = (0.1 + 0.9 * trend) * size * market

    # only trade when the target moves enough, to keep costs low
    values = raw.fillna(0.0).to_numpy()
    held = np.zeros(len(values))
    current = 0.0
    for i, v in enumerate(values):
        if abs(v - current) >= 0.1:
            current = v
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
