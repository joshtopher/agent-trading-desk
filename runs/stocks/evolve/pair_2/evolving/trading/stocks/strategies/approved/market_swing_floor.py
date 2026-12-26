import math

import numpy as np
import pandas as pd

# Market swing thresholds: cut back after SPY falls this far from its peak,
# return after it rises this far from its trough.
EXIT_FALL = 0.07
ENTRY_RISE = 0.06

# Daily volatility each full-size position is scaled towards.
RISK_TARGET = 0.013
# Size increment, and also the holding kept during a market down-swing.
SIZE_STEP = 0.25


def market_state(mkt):
    """1.0 while SPY is in an up-swing, 0.0 in a down-swing. Uses past closes only."""
    state = np.zeros(len(mkt))
    on = True
    extreme = np.nan  # peak while on, trough while off
    for i, price in enumerate(mkt):
        if np.isnan(price):
            state[i] = 1.0 if on else 0.0
            continue
        if np.isnan(extreme):
            extreme = price
        if on:
            extreme = max(extreme, price)
            if price <= extreme * (1.0 - EXIT_FALL):
                on = False
                extreme = price
        else:
            extreme = min(extreme, price)
            if price >= extreme * (1.0 + ENTRY_RISE):
                on = True
                extreme = price
        state[i] = 1.0 if on else 0.0
    return state


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    vol = close.pct_change().rolling(63, min_periods=42).std()
    raw = (RISK_TARGET / vol.replace(0.0, np.nan)).clip(upper=1.0).to_numpy()
    state = market_state(mkt.to_numpy())

    out = np.zeros(len(bars))
    size = 0.0  # up-swing position; reset in down-swings so re-entry resizes afresh
    for i in range(len(bars)):
        if state[i] == 0.0:
            size = 0.0
            out[i] = SIZE_STEP
            continue
        if not np.isnan(raw[i]):
            # Resize only on a material change, to keep turnover and costs low.
            if size == 0.0 or abs(raw[i] - size) >= SIZE_STEP:
                size = max(SIZE_STEP, math.floor(raw[i] / SIZE_STEP + 0.5) * SIZE_STEP)
                size = min(1.0, size)
        out[i] = size

    return pd.Series(out, index=bars.index)
