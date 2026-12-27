import numpy as np
import pandas as pd

MONTH = 20          # washout high, current volatility and reload window
TREND = 200         # long-run trend and volatility
TURN = 5            # SPY must close above its prior week of closes
CALM_VOL = 0.01     # daily market volatility at which sizing starts to shrink
FULL = 0.9          # exposure during a reload


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    mkt = bars["mkt_close"].ffill()
    mret = mkt.pct_change()

    # One market-wide risk scale: it cuts exposure in turbulent markets
    # without penalising individual stocks for being volatile.
    now_vol = mret.rolling(MONTH, min_periods=MONTH // 2).std()
    scale = (CALM_VOL / now_vol).clip(upper=1.0)

    # Washout: SPY below its recent high by more than one typical monthly move.
    long_vol = mret.rolling(TREND, min_periods=MONTH * 2).std()
    depth = mkt / mkt.rolling(MONTH, min_periods=MONTH // 2).max() - 1.0
    washed = depth < -(long_vol * np.sqrt(MONTH))

    # The turn soon after a washout opens a reload window.
    turn = mkt > mkt.shift(1).rolling(TURN).max()
    recent_wash = washed.astype(float).rolling(MONTH // 2, min_periods=1).max() > 0
    reload_on = (turn & recent_wash).astype(float).rolling(MONTH, min_periods=1).max() > 0

    weak = mkt < mkt.rolling(TREND, min_periods=TREND // 2).mean()

    level = pd.Series(FULL / 2, index=bars.index)
    level[weak] = FULL / 4
    level[reload_on] = FULL

    # Coarse steps keep small volatility drift from causing trades.
    target = (level * scale * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
