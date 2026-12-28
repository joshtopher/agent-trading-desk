import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Market regime latch on SPY closes.

    Risk turns on when SPY closes above its 40-day average, and off when it
    closes at its lowest level of the last 20 days. Between those events the
    previous state is kept. If both happen on one day, risk is off.
    Only closes up to and including day t are used.
    """
    mkt = bars["mkt_close"].astype(float).ffill()

    recovered = mkt > mkt.rolling(40, min_periods=40).mean()
    new_low = mkt <= mkt.rolling(20, min_periods=20).min()

    state = pd.Series(np.nan, index=bars.index)
    state[recovered] = 1.0
    state[new_low] = 0.0
    state = state.ffill()

    # A substantial core stays invested in the off state, to limit the cost
    # of being out when the market rebounds.
    position = pd.Series(0.40, index=bars.index)
    position[state == 1.0] = 0.85
    # No position until the regime has been observed at least once.
    position[state.isna()] = 0.0

    return position.clip(0.0, 1.0)
