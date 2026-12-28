import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Market regime latch on SPY closes.

    Risk turns on when SPY closes at its highest level of the last 20 days,
    and off when it closes at its lowest level of the last 20 days. Between
    those events the previous state is kept.
    Only closes up to and including day t are used.
    """
    window = 20
    mkt = bars["mkt_close"].astype(float).ffill()
    recent = mkt.rolling(window, min_periods=window)

    state = pd.Series(np.nan, index=bars.index)
    state[mkt >= recent.max()] = 1.0
    state[mkt <= recent.min()] = 0.0
    state = state.ffill()

    # A small core stays invested in the off state to catch sharp rebounds.
    position = pd.Series(0.15, index=bars.index)
    position[state == 1.0] = 0.85
    # No position until the regime has been observed at least once.
    position[state.isna()] = 0.0

    return position
