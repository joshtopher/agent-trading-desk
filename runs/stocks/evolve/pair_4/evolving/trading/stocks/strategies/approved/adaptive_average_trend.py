import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Trend following on an efficiency-adaptive (Kaufman) moving average."""
    close = bars["close"].astype(float)
    price = close.to_numpy()
    n = len(price)

    # Efficiency ratio: net move divided by total path length (1 = clean, 0 = chop).
    window = 20
    net = close.diff(window).abs()
    path = close.diff().abs().rolling(window).sum()
    efficiency = (net / path.replace(0.0, np.nan)).clip(0.0, 1.0).fillna(0.0).to_numpy()

    fast = 2.0 / (5.0 + 1.0)
    slow = 2.0 / (100.0 + 1.0)
    smooth = (efficiency * (fast - slow) + slow) ** 2

    average = np.full(n, np.nan)
    if n > 0:
        average[0] = price[0]
    for i in range(1, n):
        previous = average[i - 1]
        if math.isnan(previous):
            average[i] = price[i]
        elif math.isnan(price[i]):
            average[i] = previous
        else:
            average[i] = previous + smooth[i] * (price[i] - previous)
    average = pd.Series(average, index=bars.index)

    vol = close.pct_change().rolling(40).std()

    # Slope of the adaptive average, in units of the stock's own 10-day noise.
    slope = average.pct_change(10) / (vol * math.sqrt(10)).replace(0.0, np.nan)

    market = bars["mkt_close"].astype(float)
    market_weak = market < market.rolling(200, min_periods=100).mean()

    slope_values = slope.to_numpy()
    vol_values = vol.to_numpy()
    weak_values = market_weak.to_numpy()

    out = np.zeros(n)
    rising = False
    held = 0.0
    for i in range(n):
        s = slope_values[i]
        v = vol_values[i]
        if math.isnan(s) or math.isnan(v) or v <= 0:
            out[i] = held
            continue

        # Two separate thresholds: a flat average changes nothing.
        if s > 0.15:
            rising = True
        elif s < -0.15:
            rising = False

        target = 1.0 if rising else 0.2
        target *= min(1.0, max(0.25, 0.016 / v))
        if weak_values[i]:
            target *= 0.6

        # Trade only on a material change, to keep costs low.
        if abs(target - held) >= 0.15:
            held = target
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
