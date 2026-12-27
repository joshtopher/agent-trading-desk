import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Family: cross_sectional_momentum (change in peer rank, not its level).
    # Dropped assumption: that selective, timed entries earn enough while
    # mostly in cash. This holds every name and only tilts the size.
    close = bars["close"]

    # Smoothed six-month rank, and how far it has moved over a quarter.
    rank = bars["xs_rank_126"].rolling(10, min_periods=5).mean()
    climb = rank - rank.shift(63)

    # State with a wide band: 1 = climbing, 0 = sliding, 0.5 = settled.
    # A state holds until the move fades or reverses, which limits churn.
    state = pd.Series(np.nan, index=bars.index)
    state[climb.abs() < 0.03] = 0.5
    state[climb > 0.15] = 1.0
    state[climb < -0.15] = 0.0
    state = state.ffill().fillna(0.5)

    # Volatility sizing keeps each name's risk comparable.
    vol = close.pct_change().rolling(60, min_periods=20).std() * np.sqrt(252)
    base = (0.28 / vol).clip(lower=0.25, upper=1.0).fillna(0.5)

    # Mild market-wide cut, with a 2% band around the long average.
    mkt = bars["mkt_close"]
    gap = mkt / mkt.rolling(200, min_periods=100).mean() - 1.0
    regime = pd.Series(np.nan, index=bars.index)
    regime[gap > 0.0] = 1.0
    regime[gap < -0.02] = 0.65
    regime = regime.ffill().fillna(1.0)

    target = base * (0.4 + 0.6 * state) * regime

    # Coarse steps avoid paying costs for tiny size changes.
    position = (target * 8).round() / 8
    return position.clip(0.0, 1.0).fillna(0.0)
