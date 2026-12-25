import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the edge is in NOT owning persistent peer laggards, while staying
    # invested in everything else (no entry timing).
    close = bars["close"]

    # Medium-term peer standing, lightly smoothed. Unknown ranks count as neutral.
    rank = (bars["xs_rank_63"].fillna(0.5) + bars["xs_rank_126"].fillna(0.5)) / 2.0
    score = rank.rolling(10, min_periods=1).mean()

    # Wide exit and re-entry bands limit churn.
    state = pd.Series(np.nan, index=bars.index)
    state[score < 0.22] = 0.0
    state[score > 0.36] = 1.0
    state = state.ffill().fillna(1.0)

    # Volatility sizing in coarse steps, so small changes do not cause trades.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = (size * 5.0).round() / 5.0
    size = size.fillna(0.5)

    # Market brake: half weight while SPY is under its long average, phased in.
    mkt = bars["mkt_close"]
    weak = (mkt < mkt.rolling(200, min_periods=100).mean()).astype(float)
    brake = 1.0 - 0.5 * weak.rolling(5, min_periods=1).mean()

    signal = state * size * brake
    return signal.clip(0.0, 1.0).fillna(0.0)
