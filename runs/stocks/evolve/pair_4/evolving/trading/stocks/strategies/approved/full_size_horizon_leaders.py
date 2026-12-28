import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Rank of the six-month return that ended six months ago (months 12 to 7).
    # Until a full year of history exists, fall back to the current rank.
    older = bars["xs_rank_126"].shift(126)
    older = older.fillna(bars["xs_rank_126"])
    older = older.rolling(10, min_periods=1).mean()

    # Hysteresis: enter as a clear leader, leave only once it falls to mid-pack.
    state = pd.Series(np.nan, index=bars.index)
    state[older > 0.6] = 1.0
    state[older < 0.5] = 0.0

    return state.ffill().fillna(0.0)
