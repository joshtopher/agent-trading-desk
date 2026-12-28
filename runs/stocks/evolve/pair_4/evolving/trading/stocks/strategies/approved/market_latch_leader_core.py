import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Market regime latch on SPY closes with a momentum-weighted core.

    Risk turns on when SPY closes at its highest level of the last 40 days,
    and off when it closes at its lowest level of the last 20 days. Between
    those events the previous state is kept. In the off state each stock keeps
    a holding proportional to its 126-day relative-strength rank, so leaders
    are held and laggards are mostly sold.
    Only data up to and including day t is used.
    """
    mkt = bars["mkt_close"].astype(float).ffill()

    new_high = mkt >= mkt.rolling(40, min_periods=40).max()
    new_low = mkt <= mkt.rolling(20, min_periods=20).min()

    state = pd.Series(np.nan, index=bars.index)
    state[new_high] = 1.0
    state[new_low] = 0.0
    state = state.ffill()

    # Off-state holding: 0 for the weakest stock, 0.5 for the strongest.
    # A missing rank is treated as average.
    position = 0.5 * bars["xs_rank_126"].astype(float).fillna(0.5)
    position[state == 1.0] = 0.85
    # No position until the regime has been observed at least once.
    position[state.isna()] = 0.0

    return position.clip(0.0, 1.0)
