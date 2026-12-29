import math

import numpy as np
import pandas as pd


WINDOW = 90


def _trend_quality(log_price):
    """Annualised regression slope of log price, multiplied by the fit's R squared."""
    out = np.full(len(log_price), np.nan)
    if len(log_price) < WINDOW:
        return out
    x = np.arange(WINDOW, dtype=float)
    x = x - x.mean()
    sxx = (x * x).sum()
    windows = np.lib.stride_tricks.sliding_window_view(log_price, WINDOW)
    centred = windows - windows.mean(axis=1, keepdims=True)
    sxy = centred @ x
    syy = (centred * centred).sum(axis=1)
    slope = sxy / sxx
    r2 = np.where(syy > 0, sxy ** 2 / (sxx * np.where(syy > 0, syy, 1.0)), 0.0)
    out[WINDOW - 1:] = slope * 252.0 * r2
    return out


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float).ffill()
    quality = _trend_quality(np.log(close.to_numpy()))

    ma = close.rolling(100, min_periods=100).mean()
    vol = close.pct_change().rolling(63, min_periods=40).std() * math.sqrt(252)

    market = bars["mkt_close"].astype(float).ffill()
    market_ma = market.rolling(200, min_periods=100).mean()
    weak_market = (market < market_ma).to_numpy()

    c = close.to_numpy()
    m = ma.to_numpy()
    v = vol.to_numpy()

    position = np.zeros(len(bars))
    holding = False
    size = 0.0
    for i in range(len(bars)):
        q = quality[i]
        if np.isnan(q) or np.isnan(m[i]) or np.isnan(v[i]) or v[i] <= 0:
            continue

        if holding:
            # Wide exit band: the trend must be gone, or price well under its average.
            if q < 0.02 or c[i] < 0.95 * m[i]:
                holding = False
                size = 0.0
        elif q > 0.18 and c[i] > m[i]:
            holding = True
            size = 0.0

        if holding:
            target = min(1.0, max(0.15, 0.18 / v[i]))
            # Resize only on large changes, to keep costs low.
            if size == 0.0 or abs(target - size) > 0.3 * size:
                size = target
            position[i] = size * (0.4 if weak_market[i] else 1.0)

    return pd.Series(position, index=bars.index).clip(0.0, 1.0)
