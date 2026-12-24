"""A stock clearing its 60-day high on busy trading, while its options are still priced for calm, can force buyers to chase for weeks. Buy far calls three weeks out and hold for a 30-bagger."""

import numpy as np
import pandas as pd

BET = "call"
DISTANCE = 2.0
DAYS_TO_EXPIRY = 18
SHARE = 0.15
SELL_AT = 30
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # highest price of the previous 60 days (prev_high on today's row is yesterday's)
    ceiling = days["prev_high"].rolling(60, min_periods=60).max()
    # today's first half hour volume against the earlier 20 mornings
    usual = days["volume"].shift(1).rolling(20, min_periods=20).mean()
    busy = days["volume"] / usual

    breakout = days["price"] > ceiling
    calm = days["iv_rank"] < 0.5
    active = busy > 1.0

    # among breakouts, prefer the busiest and the cheapest
    value = busy * (1.0 - days["iv_rank"])
    return value.where(breakout & calm & active, np.nan)
