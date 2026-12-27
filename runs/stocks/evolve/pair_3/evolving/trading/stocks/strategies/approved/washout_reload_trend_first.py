import numpy as np
import pandas as pd

MONTH = 20     # short window: washout high, reload period
LONG = 200     # long window: trend average and market volatility
RISK = 0.015   # daily volatility at which a name gets full size
BASE = 0.5     # normal position
LOW = 0.2      # position while the market is in a downtrend


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # Risk sizing: volatile names get smaller positions.
    vol = close.pct_change().rolling(3 * MONTH, min_periods=MONTH).std()
    scale = (RISK / vol).clip(upper=1.0)

    # Market washout: SPY below its one-month high by more than
    # one typical monthly move.
    mvol = mkt.pct_change().rolling(LONG, min_periods=2 * MONTH).std()
    depth = mkt / mkt.rolling(MONTH, min_periods=MONTH // 2).max() - 1.0
    washed = depth < -(mvol * np.sqrt(MONTH))

    # The turn: SPY closes above its prior week's closes soon after a washout.
    turn = mkt > mkt.shift(1).rolling(MONTH // 4).max()
    recent_wash = washed.astype(float).rolling(MONTH // 2, min_periods=1).max() > 0
    trigger = turn & recent_wash
    reload_on = trigger.astype(float).rolling(MONTH, min_periods=1).max() > 0

    # Downtrend: SPY below its long average.
    weak = mkt < mkt.rolling(LONG, min_periods=LONG // 2).mean()

    level = pd.Series(BASE, index=bars.index)
    level[reload_on] = 1.0
    level[weak] = LOW  # applied last, so it overrides the reload

    # Coarse steps keep small volatility drift from causing trades.
    target = (level * scale).round(1)
    return target.fillna(0.0).clip(0.0, 1.0)
