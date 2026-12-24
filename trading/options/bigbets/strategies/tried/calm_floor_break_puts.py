"""A floor that held for a month gives way while options still price calm: stop-losses fire and the fall can run far past what was priced.
Buy two-week puts on the calmest-priced stock making a fresh 20-day low on a down-market morning."""

import numpy as np
import pandas as pd

BET = "put"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 14
SHARE = 0.25
SELL_AT = 25
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # Lowest price of the 20 days before today (prev_low on today's row is yesterday's)
    floor = days["prev_low"].rolling(20, min_periods=20).min()

    below = days["price"] < floor
    # Fresh break: the stock was not already under its floor in the past 5 mornings
    already = below.astype(float).shift(1).rolling(5, min_periods=1).max().fillna(0)
    fresh = below & (already == 0)

    cheap = days["iv_rank"] < 0.4
    market_down = days["mkt_price"] < days["mkt_prev_close"]

    signal = fresh & cheap & market_down
    # The calmer the options market is about the stock, the better
    value = 1.0 - days["iv_rank"]
    return value.where(signal, np.nan)
