import numpy as np
import pandas as pd

SWING = 20           # short window: stock volatility, washouts, recovery
TREND = 200          # long window: market trend and normal market volatility
TARGET_VOL = 0.015   # daily volatility at which a stock gets full size


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # Vote 1: the market is above its long average.
    uptrend = mkt > mkt.rolling(TREND, min_periods=SWING).mean()

    # Vote 2: the market recently fell by more than a typical move
    # from its high, and is now back above its short average.
    mvol = mkt.pct_change().rolling(TREND, min_periods=SWING).std()
    depth = mkt / mkt.rolling(SWING, min_periods=SWING).max() - 1.0
    washed = depth < -(mvol * np.sqrt(SWING))
    recent_wash = washed.astype(float).rolling(SWING, min_periods=1).max() > 0
    rebound = recent_wash & (mkt > mkt.rolling(SWING, min_periods=SWING).mean())

    # Each vote is worth half a position.
    level = (uptrend.astype(float) + rebound.astype(float)) / 2.0

    # Volatile names get smaller positions.
    vol = close.pct_change().rolling(SWING, min_periods=SWING).std()
    scale = (TARGET_VOL / vol).clip(upper=1.0)

    # Coarse steps keep small volatility drift from causing trades.
    target = (level * scale).round(1)
    return target.fillna(0.0).clip(0.0, 1.0)
