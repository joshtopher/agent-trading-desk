import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Market regime latch on SPY closes.

    Risk turns on when SPY closes at its highest level of the last 40 days,
    and off when it closes at its lowest level of the last 20 days. Between
    those events the previous state is kept. The exit window is shorter than
    the entry window, so risk is cut faster than it is restored.
    Only closes up to and including day t are used.
    """
    mkt = bars["mkt_close"].astype(float).ffill()

    new_high = mkt >= mkt.rolling(40, min_periods=40).max()
    new_low = mkt <= mkt.rolling(20, min_periods=20).min()

    state = pd.Series(np.nan, index=bars.index)
    state[new_high] = 1.0
    state[new_low] = 0.0
    state = state.ffill()

    # A small core stays invested in the off state to catch sharp rebounds.
    position = pd.Series(0.15, index=bars.index)
    position[state == 1.0] = 0.85
    # No position until the regime has been observed at least once.
    position[state.isna()] = 0.0

    return position.clip(0.0, 1.0)
