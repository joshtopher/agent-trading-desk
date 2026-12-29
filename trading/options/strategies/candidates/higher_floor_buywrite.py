"""higher_floor_buywrite: A covered call pays when shares hold up, not necessarily rise.
Write one while the past week's low stays above the prior two weeks' low (sellers not
making progress); give up only when the price itself is back under that floor at the
daily check (a brief dip does not count), and roll fortnightly."""

import numpy as np
import pandas as pd

STRUCTURE = "covered_call"
DAYS_TO_EXPIRY = 14


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()

    # Lows of completed days, and today's low up to the current minute.
    daily_low = bars["low"].groupby(day).min()
    low_so_far = bars["low"].groupby(day).cummin()

    # Lowest low of the previous 4 full days, and of the 10 days before those.
    last_four = daily_low.shift(1).rolling(4).min()
    earlier_ten = daily_low.shift(5).rolling(10).min()

    recent_floor = np.minimum(low_so_far.to_numpy(), last_four.reindex(day).to_numpy())
    old_floor = earlier_ten.reindex(day).to_numpy()

    # Enter: the last 5 days never traded down to the earlier low.
    holding = recent_floor > old_floor
    # Give up: the price now is at or under that low, not just an earlier dip.
    broken = bars["close"].to_numpy() <= old_floor

    # Roll: stand aside on the first trading day of each two-week block
    # (counted from a Monday, so holidays and year ends do not skip a roll).
    day_number = day.values.astype("datetime64[D]").astype(np.int64)
    fortnight = pd.Series((day_number - 4) // 14, index=bars.index)
    first_of_block = fortnight != fortnight.shift(1)
    roll_day = first_of_block.groupby(day).transform("max").to_numpy().astype(bool)

    # Decide once a day, at the first bar in the last half hour.
    late = bars["minutes_left"] <= 30
    decide = late & (late.astype(int).groupby(day).cumsum() == 1)

    # 1 = open or keep, 0 = close, NaN = keep whatever we had.
    want = np.full(len(bars), np.nan)
    want[decide.to_numpy() & holding] = 1.0
    want[decide.to_numpy() & (broken | roll_day)] = 0.0

    return pd.Series(want, index=bars.index).ffill().fillna(0.0)
