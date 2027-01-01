"""between_reports_condor: Between quarterly report seasons most stocks have no scheduled shock, yet options still carry premium. Sell an iron condor in those quiet weeks when IV is not low and the stock is not already trending."""

import numpy as np
import pandas as pd

STRUCTURE = "iron_condor"
DAYS_TO_EXPIRY = 21


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index
    month = np.asarray(idx.month)
    day = np.asarray(idx.day)

    # Most companies report in Jan/Apr/Jul/Oct and early in the next month.
    # Two quiet windows follow each season, with a break between them.
    first = (month % 3 == 2) & (day >= 10) & (day <= 23)    # Feb, May, Aug, Nov
    second = (month % 3 == 0) & (day <= 17)                 # Mar, Jun, Sep, Dec
    window = pd.Series(first | second, index=idx)

    close = bars["close"]
    late = bars["minutes_left"] <= 30
    # 10-day move compared with what implied volatility expected
    move = (close / close.shift(3900) - 1.0).abs()
    expected = bars["iv"] * np.sqrt(10.0 / 252.0)

    enter = (
        window
        & late
        & (bars["iv_rank"] > 0.20)      # premium is not low
        & (move < expected)             # stock is not already trending
    )

    # One entry per window (each window sits in its own month)
    block = np.asarray(idx.year) * 12 + month
    entered = enter.astype(int).groupby(block).cummax()
    first_entry = enter & (enter.astype(int).groupby(block).cumsum() == 1)

    # Price and expected move at entry, carried forward within the window
    entry_price = close.where(first_entry).groupby(block).ffill()
    limit = expected.where(first_entry).groupby(block).ffill()

    # Give up once the stock has broken out of its range, and stay out
    broke = late & ((close / entry_price - 1.0).abs() > limit)
    stopped = broke.astype(int).groupby(block).cummax()

    signal = window & (entered == 1) & (stopped == 0)
    return signal.astype(float)
