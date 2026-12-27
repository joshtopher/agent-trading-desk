import numpy as np
import pandas as pd

TARGET_VOL = 0.015  # daily volatility above which positions shrink
VOL_DAYS = 60       # window for stock and market volatility
MONTH = 20          # washout high, washout memory and reload hold
TURN_DAYS = 3       # SPY must close above this many prior closes
CORE = 0.5          # normal position; reload doubles it


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # Risk sizing: volatile names get smaller positions.
    vol = close.pct_change().rolling(VOL_DAYS, min_periods=MONTH).std()
    scale = (TARGET_VOL / vol).clip(upper=1.0)

    # Market washout: SPY below its recent high by more than one
    # month's worth of its own volatility.
    mvol = mkt.pct_change().rolling(VOL_DAYS, min_periods=MONTH).std()
    depth = mkt / mkt.rolling(MONTH, min_periods=1).max() - 1.0
    washed = depth < -(mvol * np.sqrt(MONTH))

    # The turn: SPY breaks above its last few closes soon after a washout.
    turn = mkt > mkt.shift(1).rolling(TURN_DAYS).max()
    recent_wash = washed.astype(float).rolling(MONTH, min_periods=1).max() > 0
    trigger = turn & recent_wash

    reload_on = trigger.astype(float).rolling(MONTH, min_periods=1).max() > 0

    level = pd.Series(CORE, index=bars.index)
    level[reload_on] = 2.0 * CORE

    # Coarse steps keep small volatility drift from causing trades.
    target = (level * scale * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
