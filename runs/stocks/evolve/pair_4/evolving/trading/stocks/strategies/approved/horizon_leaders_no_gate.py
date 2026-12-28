import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Rank of the six-month return that ended six months ago (months 12 to 7).
    # The 126-day lag matches the rank's own window, so it is not tuned.
    # Until a full year of history exists, fall back to the current rank.
    older = bars["xs_rank_126"].shift(126).fillna(bars["xs_rank_126"])

    # Hysteresis: enter as a leader, leave once it falls below mid-pack.
    state = pd.Series(np.nan, index=bars.index)
    state[older > 0.6] = 1.0
    state[older < 0.5] = 0.0
    state = state.ffill().fillna(0.0)

    # Smaller positions in jumpy names, in quarter steps to limit trading.
    vol = close.pct_change().rolling(63).std()
    size = (0.02 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    signal = state * size
    return signal.clip(0.0, 1.0).fillna(0.0)
