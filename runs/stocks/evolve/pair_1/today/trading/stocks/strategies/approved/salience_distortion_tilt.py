import numpy as np
import pandas as pd
import math
from numpy.lib.stride_tricks import sliding_window_view

# Salience theory of returns: days on which the stock's return differed most
# from the market's get extra weight in investors' minds. The distortion is the
# salience-weighted mean return minus the plain mean return. Positive means the
# memorable days were gains (likely overpriced); negative means they were losses.
#
# Premise: exposure is held all the time and only its size is tilted, rather
# than waiting in cash for a timing window.

WINDOW = 21
DECAY = 0.7
VOL_WINDOW = 42
TARGET_VOL = 0.17


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ret = close.pct_change()
    mkt = bars["mkt_close"].astype(float).pct_change()

    # How far each day stood out from the market, scaled by the size of moves.
    salience = (ret - mkt).abs() / (ret.abs() + mkt.abs() + 0.1)

    n = len(bars)
    distortion = np.full(n, np.nan)

    if n >= WINDOW:
        r = sliding_window_view(ret.to_numpy(dtype=float), WINDOW)
        s = sliding_window_view(salience.to_numpy(dtype=float), WINDOW)

        # Rank 1 = most salient day in the window; ties share the average rank.
        greater = (s[:, None, :] > s[:, :, None]).sum(axis=2)
        equal = (s[:, None, :] == s[:, :, None]).sum(axis=2)
        rank = 1.0 + greater + (equal - 1.0) / 2.0

        w = DECAY ** rank
        w = w / w.mean(axis=1, keepdims=True)

        value = (w * r).mean(axis=1) - r.mean(axis=1)
        value[np.isnan(r).any(axis=1)] = np.nan
        distortion[WINDOW - 1:] = value

    distortion = pd.Series(distortion, index=bars.index)

    # Put the distortion in units of the stock's own daily volatility.
    scaled = distortion / ret.rolling(WINDOW).std().replace(0.0, np.nan)
    scaled = scaled.rolling(5, min_periods=1).mean()

    # Lean toward salient-loss names, away from salient-gain names.
    tilt = (0.65 - 0.9 * scaled).clip(lower=0.15, upper=1.0)

    vol = ret.rolling(VOL_WINDOW).std() * math.sqrt(252)
    size = (TARGET_VOL / vol.replace(0.0, np.nan)).clip(upper=1.0)

    position = (tilt * size).rolling(3, min_periods=1).mean()

    # Coarse steps avoid paying costs on tiny adjustments.
    position = (position * 20.0).round() / 20.0

    position = position.where(scaled.notna() & size.notna(), 0.0)
    return position.fillna(0.0).clip(0.0, 1.0)
