import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Calendar position of the NEXT session, derived from today's date alone.
    # Weekdays stand in for trading days, so holidays shift the window slightly.
    idx = pd.DatetimeIndex(bars.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    today = idx.values.astype("datetime64[D]")
    nxt = np.busday_offset(today, 1, roll="backward")
    month = nxt.astype("datetime64[M]")
    month_start = month.astype("datetime64[D]")
    month_end = (month + 1).astype("datetime64[D]")
    elapsed = np.busday_count(month_start, nxt) + 1   # 1 = first weekday of month
    remaining = np.busday_count(nxt, month_end)       # 1 = last weekday of month
    window = pd.Series((elapsed <= 4) | (remaining <= 4), index=bars.index)

    mkt = bars["mkt_close"]
    market_up = mkt > mkt.rolling(200, min_periods=100).mean()

    # Equal halves: one for the market trend, one for the turn of the month.
    signal = 0.5 * market_up.astype(float) + 0.5 * window.astype(float)

    return signal.fillna(0.0).clip(0.0, 1.0)
