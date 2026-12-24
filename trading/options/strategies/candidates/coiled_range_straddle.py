"""coiled_range_straddle: A week pinned in a range far tighter than IV implies, while IV is not high for the year, tends to end in a breakout. Buy a 30-day straddle when the coil first forms and hold 5 days."""

import numpy as np
import pandas as pd

STRUCTURE = "straddle"
DAYS_TO_EXPIRY = 30

RANGE_DAYS = 5      # length of the quiet window, today included
COIL = 1.0          # window range must be below this many implied 5-day moves
MAX_IV_RANK = 0.6   # do not buy when options are expensive for the year
FRESH_DAYS = 3      # the coil must not have been present on the previous days
HOLD_DAYS = 5       # trading days held: if no breakout within a week, stop paying time decay


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)

    # Today's range so far (only rows up to the current minute).
    high_so_far = bars["high"].groupby(day).cummax()
    low_so_far = bars["low"].groupby(day).cummin()

    # Completed earlier days.
    daily_high = bars["high"].groupby(day).max()
    daily_low = bars["low"].groupby(day).min()
    prior_high = daily_high.shift(1).rolling(RANGE_DAYS - 1).max()
    prior_low = daily_low.shift(1).rolling(RANGE_DAYS - 1).min()

    window_high = np.maximum(high_so_far, day.map(prior_high))
    window_low = np.minimum(low_so_far, day.map(prior_low))
    # np.maximum keeps NaN, so the first days never qualify.
    implied_move = bars["iv"] * np.sqrt(RANGE_DAYS / 252.0)
    ratio = (window_high - window_low) / bars["close"] / implied_move

    coiled = (ratio < COIL) & (bars["iv_rank"] < MAX_IV_RANK)

    # One decision per day, at the first minute within the last half hour.
    late = bars["minutes_left"] <= 30
    late_days = day[late]
    decision_times = late_days[~late_days.duplicated()].index

    out = pd.Series(np.nan, index=bars.index)
    if len(decision_times) > 0:
        all_days = daily_high.index
        flags = pd.Series(
            coiled.loc[decision_times].to_numpy(dtype=float),
            index=day.loc[decision_times].to_numpy(),
        ).reindex(all_days, fill_value=0.0)

        before = flags.shift(1).rolling(FRESH_DAYS, min_periods=1).max().fillna(0.0)
        fresh = ((flags == 1.0) & (before == 0.0)).astype(float)
        state = fresh.rolling(HOLD_DAYS, min_periods=1).max()

        out.loc[decision_times] = state.reindex(
            day.loc[decision_times].to_numpy()
        ).to_numpy()

    return out.ffill().fillna(0.0).astype(float)
