"""Results come about every 63 trading days. A few days before the next one is due, while the stock is quiet and the last report's jump dwarfs today's priced move, buy a call and a put and hold through it."""

import numpy as np
import pandas as pd

BET = "both"
DISTANCE = 1.0
DAYS_TO_EXPIRY = 14
SHARE = 0.2
SELL_AT = 10
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # Overnight jump and first half hour volume, each against what is normal for this stock.
    gap = (days["open"] / days["prev_close"] - 1).abs()
    usual_gap = gap.rolling(50, min_periods=30).median()
    usual_volume = days["volume"].rolling(50, min_periods=30).median()

    # A day that looks like a results report: a large jump on heavy trading.
    report = (gap > 0.04) & (gap > 3 * usual_gap) & (days["volume"] > 1.5 * usual_volume)
    jump = gap.where(report, 0.0)

    # A report 57 to 61 trading days ago means the next one is likely a few days ahead.
    echo = pd.concat([jump.shift(k) for k in range(57, 62)], axis=1).max(axis=1)

    # The move the options market expects over about a week and a half.
    priced = days["iv"] * np.sqrt(7 / 252)
    ratio = echo / priced

    # Still calm: nothing has started today.
    quiet = (days["price"] / days["prev_close"] - 1).abs() < 0.02

    wanted = (ratio > 1.0) & quiet
    return ratio.where(wanted)
