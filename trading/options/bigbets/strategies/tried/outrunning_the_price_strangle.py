"""When a stock has been swinging far more than its options price in, and is thrashing again this morning, big moves are clustering. Buy a far call and put ending in 1-2 days and wait for a violent run either way."""

import numpy as np
import pandas as pd

BET = "both"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 1
SHARE = 0.15
SELL_AT = 25
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # the daily move the options market is pricing
    daily = days["iv"] / np.sqrt(252)
    daily = daily.where(daily > 0)

    # true range of each finished day (yesterday and earlier)
    before = days["prev_close"].shift(1)
    top = np.maximum(days["prev_high"], before)
    bottom = np.minimum(days["prev_low"], before)
    true_range = (top - bottom) / before

    # how far the stock has really been swinging, against what is priced
    hot = true_range.rolling(5).mean() / daily

    # this morning, including the overnight gap, already covers a full priced day or more
    high_now = np.maximum(days["high"], days["prev_close"])
    low_now = np.minimum(days["low"], days["prev_close"])
    morning = (high_now - low_now) / days["prev_close"] / daily

    signal = (hot > 1.8) & (morning > 1.5)
    return (hot + morning).where(signal)
