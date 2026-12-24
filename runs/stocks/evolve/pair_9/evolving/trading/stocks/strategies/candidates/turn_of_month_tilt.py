import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Turn-of-month seasonality with a small core position, scaled by market trend.

    The calendar position of the next session is derived from today's date alone
    (weekday arithmetic), so no future row of `bars` is ever read.
    """
    index = pd.DatetimeIndex(bars.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    today = index.values.astype("datetime64[D]")

    # Next weekday after today: the session whose return this signal earns.
    # Exchange holidays are ignored, which only shifts the window by a day.
    nxt = np.busday_offset(today, 1, roll="backward")
    month = nxt.astype("datetime64[M]")
    month_start = month.astype("datetime64[D]")
    next_month_start = (month + 1).astype("datetime64[D]")

    day_of_month = np.busday_count(month_start, nxt) + 1
    days_left = np.busday_count(nxt, next_month_start)  # includes nxt itself

    in_window = (day_of_month <= 3) | (days_left <= 4)

    mkt = bars["mkt_close"]
    average = mkt.rolling(200, min_periods=100).mean()
    # Before enough history exists, treat the market as healthy.
    weak = (mkt < average).to_numpy()

    strong_position = np.where(in_window, 1.0, 0.3)
    weak_position = np.where(in_window, 0.5, 0.0)
    position = np.where(weak, weak_position, strong_position)

    return pd.Series(position, index=bars.index, dtype=float)
