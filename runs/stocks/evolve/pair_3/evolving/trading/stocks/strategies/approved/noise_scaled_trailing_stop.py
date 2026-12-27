"""Noise-scaled trailing stops on a volatility-sized core.

The last rejections assumed that exposure set by volatility or the calendar, with
no reaction to a stock's own price path, would be enough to control losses. This
drops that: exposure is cut when price falls far from its recent high, measured
in units of the stock's own typical daily range.
"""
import numpy as np
import pandas as pd


def _stop_state(close, stop, breakout):
    """1.0 while the trend is intact, 0.0 after a stop break. Uses past rows only."""
    state = np.ones(len(close))
    intact = True
    for i in range(len(close)):
        if intact:
            if close[i] < stop[i]:  # False while stop is NaN
                intact = False
        elif close[i] > breakout[i]:
            intact = True
        state[i] = 1.0 if intact else 0.0
    return state


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    prev = close.shift(1)

    true_range = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(42, min_periods=21).mean()
    peak = close.rolling(84, min_periods=21).max()

    # Re-entry: close above the highest close of the previous 30 days.
    breakout = prev.rolling(30, min_periods=15).max()

    c = close.to_numpy(dtype=float)
    b = breakout.to_numpy(dtype=float)
    near = _stop_state(c, (peak - 4.0 * atr).to_numpy(dtype=float), b)
    far = _stop_state(c, (peak - 7.5 * atr).to_numpy(dtype=float), b)

    trend = 0.25 + 0.35 * near + 0.40 * far

    vol = close.pct_change().rolling(63, min_periods=21).std() * np.sqrt(252)
    size = (0.25 / vol).clip(lower=0.2, upper=1.0)

    target = trend * size
    # Coarse steps avoid paying costs for tiny daily resizes.
    target = (target * 10.0).round() / 10.0

    return target.fillna(0.0).clip(0.0, 1.0)
