import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Hold every stock broadly; size changes only with the calendar and the
    # stock's own volatility.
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
    window = pd.Series((remaining <= 4) | (elapsed <= 2), index=bars.index)
    calendar_size = pd.Series(np.where(window, 1.0, 0.4), index=bars.index)

    # Stock risk scale, refreshed only when a window opens to limit churn.
    # Flat until there is enough history to measure volatility.
    ret = bars["close"].pct_change()
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    scale = (0.25 / vol).clip(upper=1.0)
    opens = window & ~window.shift(1, fill_value=False)
    scale = scale.where(opens).ffill()

    signal = calendar_size * scale
    return signal.fillna(0.0).clip(0.0, 1.0)
