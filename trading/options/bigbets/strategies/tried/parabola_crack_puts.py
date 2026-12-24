"""A stock that has run up fast is crowded with late buyers. The first morning it trades under all of yesterday's range, they rush out together, so buy puts below it and give the fall two weeks."""

import numpy as np
import pandas as pd

BET = "put"
DISTANCE = 1.2
DAYS_TO_EXPIRY = 14
SHARE = 0.2
SELL_AT = 20
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # How far the stock ran over the 20 trading days ending yesterday
    run = days["prev_close"] / days["prev_close"].shift(20) - 1.0

    # The crack: at 10:00 the price is already below yesterday's whole range
    crack = days["price"] < days["prev_low"]

    # Among several cracks on one day, take the biggest earlier run-up
    return run.where((run > 0.12) & crack, np.nan)
