import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # Risk sizing: volatile names get smaller positions.
    vol = close.pct_change().rolling(60, min_periods=20).std()
    scale = (0.015 / vol).clip(upper=1.0)

    # Market-wide washout: SPY well below its 20-day high, measured
    # in units of its own longer-run volatility.
    mret = mkt.pct_change()
    mvol = mret.rolling(120, min_periods=40).std()
    depth = mkt / mkt.rolling(20, min_periods=10).max() - 1.0
    washed = depth < -(mvol * np.sqrt(20) * 1.0)

    # The turn: SPY closes above its prior 3-day high close soon after a washout.
    turn = mkt > mkt.shift(1).rolling(3).max()
    recent_wash = washed.astype(float).rolling(10, min_periods=1).max() > 0
    trigger = turn & recent_wash

    # The reload window stays open for about a month after the turn.
    reload_on = trigger.astype(float).rolling(20, min_periods=1).max() > 0

    # Slow downtrend: SPY below its 200-day average (with a small band).
    sma = mkt.rolling(200, min_periods=100).mean()
    ratio = mkt / sma
    state = pd.Series(np.nan, index=bars.index)
    state[ratio < 0.98] = 1.0
    state[ratio > 1.01] = 0.0
    weak = state.ffill().fillna(0.0) > 0.5

    level = pd.Series(0.45, index=bars.index)
    level[weak] = 0.15
    level[reload_on] = 0.90

    # Coarse steps keep small volatility drift from causing trades.
    target = (level * scale * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
