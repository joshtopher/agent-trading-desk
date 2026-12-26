import numpy as np
import pandas as pd

# The market changes direction after moving this far from its last peak or trough.
SWING = 0.07

# Window for each stock's daily volatility, and the level a full position is scaled towards.
VOL_DAYS = 63
RISK_TARGET = 0.01

# Position sizes move in quarters, which keeps turnover and costs low.
SIZE_STEP = 0.25


def market_is_up(mkt):
    """True while the market is in an up-swing. Uses past closes only."""
    state = np.ones(len(mkt), dtype=bool)
    up = True
    extreme = np.nan  # peak while up, trough while down
    for i, price in enumerate(mkt):
        if not np.isnan(price):
            if np.isnan(extreme):
                extreme = price
            extreme = max(extreme, price) if up else min(extreme, price)
            turned = price <= extreme * (1 - SWING) if up else price >= extreme * (1 + SWING)
            if turned:
                up = not up
                extreme = price
        state[i] = up
    return state


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    vol = close.pct_change().rolling(VOL_DAYS).std()
    raw = (RISK_TARGET / vol.replace(0.0, np.nan)).clip(upper=1.0).to_numpy()
    up = market_is_up(mkt.to_numpy())

    out = np.zeros(len(bars))
    size = 0.0
    for i in range(len(bars)):
        if not up[i]:
            size = 0.0
        elif not np.isnan(raw[i]):
            # Resize only when the target has moved by a full step.
            if size == 0.0 or abs(raw[i] - size) >= SIZE_STEP:
                size = max(SIZE_STEP, np.round(raw[i] / SIZE_STEP) * SIZE_STEP)
        out[i] = size

    return pd.Series(out, index=bars.index)
