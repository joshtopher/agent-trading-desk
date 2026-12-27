"""Multi-horizon trend ladder.

The three latest rejections relied on a narrow timing signal that was rarely or
lightly invested. This one is invested by default and uses each stock's own
trend only to decide how much to step back.
"""
import math

import numpy as np
import pandas as pd

WINDOWS = (50, 100, 200)
FLOOR = 0.15          # exposure kept when every trend is broken
TARGET_VOL = 0.28     # annualised volatility that earns a full-size position
BAND_DAYS = 1.0       # band half-width, in units of one day's volatility
MIN_STEP = 0.12       # ignore smaller changes in target position


def _trend_state(close, average, band):
    """1.0 above the upper band, 0.0 below the lower band, else unchanged.

    Starts neutral (0.5) until the average exists and a band is crossed.
    """
    raw = pd.Series(np.nan, index=close.index)
    raw[close > average * (1.0 + band)] = 1.0
    raw[close < average * (1.0 - band)] = 0.0
    return raw.ffill().fillna(0.5)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    returns = close.pct_change()

    daily_vol = returns.rolling(63, min_periods=20).std()
    band = (BAND_DAYS * daily_vol).clip(lower=0.005, upper=0.04).fillna(0.02)

    votes = pd.Series(0.0, index=close.index)
    for window in WINDOWS:
        average = close.rolling(window, min_periods=window).mean()
        votes = votes + _trend_state(close, average, band)
    strength = votes / len(WINDOWS)

    annual_vol = daily_vol * math.sqrt(252.0)
    size = (TARGET_VOL / annual_vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = size.fillna(0.5)

    target = ((FLOOR + (1.0 - FLOOR) * strength) * size).clip(0.0, 1.0)

    held = 0.0
    out = np.zeros(len(target))
    for i, value in enumerate(target.to_numpy()):
        if np.isfinite(value) and abs(value - held) >= MIN_STEP:
            held = float(value)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
