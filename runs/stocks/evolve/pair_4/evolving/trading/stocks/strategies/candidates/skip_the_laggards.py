import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Rank of the six-month return that ended six months ago (months 12 to 7).
    # Until a full year of history exists, fall back to the current rank.
    older = bars["xs_rank_126"].shift(126)
    older = older.fillna(bars["xs_rank_126"])
    older = older.rolling(10, min_periods=1).mean()

    # Hold everything except the laggards, to stay broadly diversified.
    state = (older > 0.3).astype(float)

    # Smaller positions in jumpy names, in coarse steps to limit trading.
    vol = close.pct_change().rolling(63, min_periods=21).std()
    size = (0.018 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4
    size = size.fillna(0.5)

    signal = state * size
    return signal.clip(0.0, 1.0).fillna(0.0)
