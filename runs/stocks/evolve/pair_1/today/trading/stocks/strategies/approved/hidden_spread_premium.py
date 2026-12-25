import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    log_close = np.log(close)
    mid = (np.log(bars["high"].astype(float)) + np.log(bars["low"].astype(float))) / 2.0

    # Abdi-Ranaldo effective spread estimate. Each term pairs yesterday's close
    # with yesterday's and today's range midpoints, so it is known at today's close.
    prev_close = log_close.shift(1)
    term = (prev_close - mid.shift(1)) * (prev_close - mid)
    spread_sq = 4.0 * term.rolling(126, min_periods=63).mean()
    spread = np.sqrt(spread_sq.clip(lower=0.0))

    ret = close.pct_change()
    long_vol = ret.rolling(126, min_periods=63).std()

    # Spread per unit of daily volatility separates trading friction from plain risk.
    ratio = spread / long_vol.replace(0.0, np.nan)
    tilt = (ratio / 0.8).clip(0.0, 1.0)
    tilt = tilt.ewm(span=21, adjust=False).mean().fillna(0.4)

    # Volatility sizing: the faster of two estimates cuts risk quickly in stress.
    short_vol = ret.rolling(21, min_periods=21).std()
    risk = np.maximum(short_vol, long_vol.fillna(short_vol))
    size = (0.011 / risk.replace(0.0, np.nan)).clip(upper=1.0)

    target = size * (0.25 + 0.75 * tilt)
    target = target.ewm(span=5, adjust=False).mean()
    target = (target * 20.0).round() / 20.0

    return target.fillna(0.0).clip(0.0, 1.0)
