"""washout_rejection_put_spread: When a stock falls more than its implied daily move intraday but wins back over half by late day, buyers have absorbed the selling while puts stay bid. Sell a put spread and hold 6 days.

There is no early stop: the spread itself caps the loss, and a retest of the washout low
is left room to recover.
"""

import numpy as np
import pandas as pd

STRUCTURE = "bull_put_spread"
DAYS_TO_EXPIRY = 10

# Drop needed, in units of the implied one-day move
DROP_MOVES = 1.0
# Share of the drop that must be won back by the check time
RECOVERY = 0.5
# Sessions held after the entry day
HOLD_DAYS = 6


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    dates = bars.index.normalize()
    day_no = pd.Series(pd.factorize(dates)[0], index=bars.index)

    # Low of the day so far (uses only rows up to the current minute)
    low_so_far = bars["low"].groupby(day_no).cummin()

    # One check per day: the first minute with 30 minutes or less left
    late = bars["minutes_left"] <= 30
    earlier_late = late.astype(float).groupby(day_no).cumsum()
    check = late & (earlier_late == 1)

    daily_move = bars["prev_close"] * bars["iv"] / np.sqrt(252.0)
    drop = bars["prev_close"] - low_so_far
    washed_out = drop >= DROP_MOVES * daily_move
    recovered = (bars["close"] - low_so_far) >= RECOVERY * drop
    trigger = check & washed_out & recovered

    # Day of the latest trigger (NaN before the first one, which compares as False)
    entry_day = day_no.where(trigger).ffill()

    hold = (day_no - entry_day) <= HOLD_DAYS
    return hold.astype(float)
