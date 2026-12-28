import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Rank of the six-month return that ended six months ago (months 12 to 7).
    # Until a full year of history exists, fall back to the current rank.
    older = bars["xs_rank_126"].shift(126)
    older = older.fillna(bars["xs_rank_126"])
    older = older.rolling(10, min_periods=1).mean()

    # Hysteresis: enter as a clear leader, leave only once it falls to mid-pack.
    state = pd.Series(np.nan, index=bars.index)
    state[older > 0.62] = 1.0
    state[older < 0.48] = 0.0
    state = state.ffill().fillna(0.0)

    # Smaller positions in jumpy names, in coarse steps to limit trading.
    vol = close.pct_change().rolling(63, min_periods=21).std()
    size = (0.018 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4
    size = size.fillna(0.5)

    # Momentum tends to crash in falling markets, so trim exposure there.
    mkt = bars["mkt_close"]
    slow = mkt.rolling(200, min_periods=100).mean()
    gate = pd.Series(1.0, index=bars.index)
    gate[mkt < slow] = 0.4

    signal = state * size * gate
    return signal.clip(0.0, 1.0).fillna(0.0)
