import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]

    # Negative volume index: cumulate returns only on days with lower volume
    # than the day before.
    ret = np.log(close / close.shift(1))
    quiet = volume < volume.shift(1)
    nvi = ret.where(quiet, 0.0).fillna(0.0).cumsum()

    above_trend = (nvi > nvi.ewm(span=150, adjust=False).mean()).astype(float)
    rising = (nvi > nvi.shift(63)).astype(float)
    vote = 0.5 * above_trend + 0.5 * rising

    # Market state: share of two SPY averages that SPY is above.
    mkt = bars["mkt_close"]
    fast = (mkt > mkt.rolling(50, min_periods=50).mean()).astype(float)
    slow = (mkt > mkt.rolling(150, min_periods=100).mean()).astype(float)
    # Three-day smoothing limits one-day whipsaws.
    state = (0.5 * fast + 0.5 * slow).rolling(3, min_periods=1).mean()
    gate = 0.15 + 0.85 * state

    position = (0.1 + 0.85 * vote) * gate
    position = (position * 10).round() / 10

    # Stay flat until there is enough history for the quiet-day line.
    ready = pd.Series(np.arange(len(bars)) >= 126, index=bars.index)
    position = position.where(ready, 0.0)

    return position.fillna(0.0).clip(0.0, 1.0)
