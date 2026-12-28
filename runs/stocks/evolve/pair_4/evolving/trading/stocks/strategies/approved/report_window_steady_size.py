import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold a small core, and much more when a company report is likely due.

    Report days are not given, so they are inferred from past days that had
    both unusual volume and an unusual overnight gap. Companies report on a
    regular calendar, so each such day projects a likely date one quarter and
    one year later. Only events already seen are used.
    """
    volume = bars["volume"].astype(float)
    prev_close = bars["close"].shift(1)
    gap = (bars["open"] / prev_close - 1.0).abs()

    # Compare each day with what was normal before it.
    usual_volume = volume.rolling(63, min_periods=40).median().shift(1)
    usual_gap = gap.rolling(63, min_periods=40).median().shift(1)

    dates = pd.DatetimeIndex(bars.index)
    # Third Fridays have heavy volume for option expiry, not for news.
    expiry = (dates.dayofweek == 4) & (dates.day >= 15) & (dates.day <= 21)

    event = (
        (volume > 1.7 * usual_volume)
        & (gap > 2.5 * usual_gap)
        & (gap > 0.015)
    ).to_numpy() & ~np.asarray(expiry)

    day = dates.values.astype("datetime64[D]").astype(np.int64)
    event_days = day[event]

    def seen_between(low, high):
        # True where some event day falls in [day + low, day + high]; both < 0.
        left = np.searchsorted(event_days, day + low, side="left")
        right = np.searchsorted(event_days, day + high, side="right")
        return right > left

    # A report is expected from 2 days ago to 12 calendar days ahead.
    due_after_quarter = seen_between(-91 - 2, -91 + 12)
    due_after_year = seen_between(-364 - 2, -364 + 12)
    due = due_after_quarter | due_after_year

    # Fixed sizes: no market timing, so trades come only from the calendar.
    return pd.Series(np.where(due, 0.7, 0.2), index=bars.index)
