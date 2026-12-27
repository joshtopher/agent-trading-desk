import numpy as np
import pandas as pd

SWING = 20          # short window: washouts, rebounds, minimum history
TREND = 200         # long window: market trend, stock and market volatility
TARGET_VOL = 0.01   # daily volatility a full position aims for
HALF = 0.5          # level when the market is neither trending nor rebounding


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # Volatile names get smaller positions. A long window keeps sizes steady.
    vol = close.pct_change().rolling(TREND, min_periods=SWING).std()
    scale = (TARGET_VOL / vol).clip(upper=1.0)

    uptrend = mkt > mkt.rolling(TREND, min_periods=SWING).mean()

    # Washout: SPY fell from its recent high by more than a typical move.
    mvol = mkt.pct_change().rolling(TREND, min_periods=SWING).std()
    depth = mkt / mkt.rolling(SWING, min_periods=SWING).max() - 1.0
    washed = depth < -(mvol * np.sqrt(SWING))

    # Rebound: a recent washout, and SPY is back above its short average.
    recent_wash = washed.astype(float).rolling(SWING, min_periods=1).max() > 0
    rebound = recent_wash & (mkt > mkt.rolling(SWING, min_periods=SWING).mean())

    level = pd.Series(HALF, index=bars.index)
    level[uptrend | rebound] = 1.0

    # Coarse steps keep small volatility drift from causing trades.
    target = (level * scale).round(1)
    return target.fillna(0.0).clip(0.0, 1.0)
