"""Variance-managed exposure.

The last rejected ideas all waited in cash for a short entry window (a dip, a
washout, a calendar date) and earned too little. This one drops that premise:
it is invested by default and only decides HOW MUCH to hold, from risk alone.
No trend, momentum or price-direction filter is used.
"""

import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    annual = math.sqrt(252)

    stock_vol = close.pct_change().ewm(span=30, min_periods=30).std() * annual
    mkt_vol = mkt.pct_change().ewm(span=20, min_periods=20).std() * annual

    # The stock's normal volatility, judged only against its own past year.
    stock_base = stock_vol.rolling(252, min_periods=126).median()

    # Market: inverse-variance scaling above a 15% annualised level.
    market_scale = ((0.15 / mkt_vol) ** 2).clip(upper=1.0)
    # Stock: cut when it is more turbulent than usual for itself.
    own_scale = (stock_base / stock_vol).clip(upper=1.0)
    # Cross-stock risk budget: wild names get smaller positions.
    size = (0.30 / stock_vol).clip(upper=1.0)

    target = (market_scale * own_scale * size).replace([np.inf, -np.inf], np.nan)
    target = target.fillna(0.0).clip(0.0, 1.0).to_numpy()

    # Trade only on meaningful changes, to keep turnover and costs low.
    position = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target):
        if want < 0.15:
            held = 0.0
        elif held == 0.0:
            if want >= 0.25:
                held = want
        elif abs(want - held) >= 0.25:
            held = want
        position[i] = held

    return pd.Series(position, index=bars.index)
