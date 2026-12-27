import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]

    # Where today's volume sits within its own trailing 50 days (past data only).
    rank = volume.rolling(50, min_periods=30).rank(pct=True)
    heavy = (rank >= 0.9).astype(float)
    thin = (rank <= 0.1).astype(float)
    net = heavy.rolling(20, min_periods=1).sum() - thin.rolling(20, min_periods=1).sum()

    level = pd.Series(0.7, index=bars.index)
    level[net >= 2] = 1.0
    level[net <= -2] = 0.4

    # Coarse volatility sizing, to keep drawdowns contained without churning.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.30 / vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.7)
    size = (size * 10).round() / 10

    # Market-wide brake with a 2% band so it does not flip back and forth.
    mkt = bars["mkt_close"]
    ratio = mkt / mkt.rolling(200, min_periods=100).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[ratio > 1.01] = 1.0
    state[ratio < 0.99] = 0.6
    brake = state.ffill().fillna(1.0)

    signal = level * size * brake
    return signal.clip(0.0, 1.0).fillna(0.0)
