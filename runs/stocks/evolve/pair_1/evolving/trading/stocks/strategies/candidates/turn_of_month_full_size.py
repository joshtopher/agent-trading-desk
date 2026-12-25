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
    window = pd.Series((elapsed <= 3) | (remaining <= 4), index=bars.index)

    # Market state.
    mkt = bars["mkt_close"]
    market_up = mkt > mkt.rolling(200, min_periods=100).mean()

    signal = pd.Series(0.0, index=bars.index)
    signal[market_up & ~window] = 0.25
    signal[market_up & window] = 1.0
    signal[~market_up & window] = 0.3

    return signal.fillna(0.0).clip(0.0, 1.0)
