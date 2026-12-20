"""pullback_reclaim_breakout: In uptrends (close > 200d SMA), a stock that was below its 20d mean and then closes above its prior 5-day high has broken out of the pullback range, so the dip is over.
Hold up to 8 days, exiting early if close falls back under the 20d mean."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    sma200 = close.rolling(200).mean()
    sma20 = close.rolling(20).mean()
    prior_high5 = high.shift(1).rolling(5).max()
    was_below = close.shift(1) < sma20.shift(1)
    entry = (close > sma200) & was_below & (close > prior_high5) & (close > sma20 * 0.0)
    entry = entry.fillna(False).values
    below_mean = (close < sma20).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    held = 0
    for i in range(n):
        if held > 0:
            held += 1
            if held > 8 or below_mean[i]:
                held = 0
        if held == 0 and entry[i]:
            held = 1
        pos[i] = 1.0 if held > 0 else 0.0
    return pd.Series(pos, index=bars.index)
