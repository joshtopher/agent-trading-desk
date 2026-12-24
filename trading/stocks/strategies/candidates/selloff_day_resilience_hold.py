"""Selloff-day resilience: buy stocks that hold up while the market sells off.

Entry (at the close of day t):
  * SPY's return is worse than -1 standard deviation of its prior 60 daily returns,
  * the stock closes flat or up that same day,
  * the stock is above its 200-day SMA.
Exit: after HOLD_DAYS sessions, or earlier on a close below the signal day's low.
A new qualifying day while holding restarts the clock and resets the stop.
"""

import numpy as np
import pandas as pd

HOLD_DAYS = 8


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    low = bars["low"]

    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].pct_change()
    # Shift so today's move is measured against volatility known before today.
    mkt_std = mkt_ret.rolling(60).std().shift(1)
    trend = close > close.rolling(200).mean()

    entry = (mkt_ret < -mkt_std) & (ret >= 0) & trend

    entry_values = entry.to_numpy()
    close_values = close.to_numpy()
    low_values = low.to_numpy()
    position = np.zeros(len(bars))

    days_left = 0
    stop = 0.0
    for i in range(len(bars)):
        if entry_values[i]:
            days_left = HOLD_DAYS
            stop = low_values[i]
        elif days_left > 0:
            days_left -= 1
            if close_values[i] < stop:
                days_left = 0
        if days_left > 0:
            position[i] = 1.0

    return pd.Series(position, index=bars.index)
