import numpy as np
import pandas as pd

FAST = 20       # washout lookback and reload holding days
SLOW = 200      # market trend average
TURN = 5        # days for the turn-up breakout
RISK = 0.015    # daily volatility above which a stock is sized down
STEP = 0.3      # exposure step: downtrend 1x, normal 2x, reload 3x


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # Risk sizing: volatile names get smaller positions.
    vol = close.pct_change().rolling(3 * FAST, min_periods=FAST).std()
    scale = (RISK / vol).clip(upper=1.0)

    # Market washout: SPY far below its recent high relative to its own volatility.
    mvol = mkt.pct_change().rolling(SLOW // 2, min_periods=2 * FAST).std()
    depth = mkt / mkt.rolling(FAST, min_periods=FAST // 2).max() - 1.0
    washed = depth < -(mvol * np.sqrt(FAST))

    # The turn: SPY closes above its prior short-term high soon after a washout.
    turn = mkt > mkt.shift(1).rolling(TURN).max()
    recent_wash = washed.astype(float).rolling(2 * TURN, min_periods=1).max() > 0
    trigger = turn & recent_wash
    reload_on = trigger.astype(float).rolling(FAST, min_periods=1).max() > 0

    # Slow downtrend: SPY below its long average.
    weak = mkt < mkt.rolling(SLOW, min_periods=SLOW // 2).mean()

    level = pd.Series(2 * STEP, index=bars.index)
    level[weak] = STEP
    level[reload_on] = 3 * STEP

    # Coarse steps keep small volatility drift from causing trades.
    target = (level * scale).round(1)
    return target.fillna(0.0).clip(0.0, 1.0)
