import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Hold every stock broadly; size changes only with the calendar.
    idx = pd.DatetimeIndex(bars.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)

    # Calendar position uses only today's date (weekday arithmetic), never
    # the later rows of the index.
    days = idx.values.astype("datetime64[D]")
    months = days.astype("datetime64[M]")
    month_start = months.astype("datetime64[D]")
    next_month_start = (months + 1).astype("datetime64[D]")
    one = np.timedelta64(1, "D")
    elapsed = np.busday_count(month_start, days + one)
    remaining = np.busday_count(days + one, next_month_start)

    # True when the NEXT session is one of the last 4 or first 3 of a month.
    window = (remaining <= 4) | (elapsed <= 2)
    return pd.Series(np.where(window, 1.0, 0.4), index=bars.index)
