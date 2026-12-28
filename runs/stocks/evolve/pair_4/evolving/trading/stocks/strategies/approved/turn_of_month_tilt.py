import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)

    # Calendar position from each date alone (weekdays; exchange holidays ignored).
    # It never looks at later rows of the data: the calendar is known in advance.
    days = idx.values.astype("datetime64[D]")
    month = days.astype("datetime64[M]")
    month_start = month.astype("datetime64[D]")
    next_start = (month + 1).astype("datetime64[D]")
    one = np.timedelta64(1, "D")

    left_after_today = np.busday_count(days + one, next_start)
    done_through_today = np.busday_count(month_start, days + one)

    # The position set today earns tomorrow's return, so test where tomorrow falls:
    # one of the last 4 sessions of this month, or the first 3 of the next.
    in_window = (left_after_today <= 4) | (done_through_today <= 2)

    close = bars["close"]
    mkt = bars["mkt_close"]

    # Slow market state: only decides how much to keep outside the window.
    mkt_up = mkt >= mkt.rolling(200, min_periods=100).mean()
    mkt_up = mkt_up | mkt.rolling(200, min_periods=100).mean().isna()
    off_level = np.where(mkt_up.values, 0.45, 0.15)

    # Stock risk sizing, refreshed only on the first session of each month to save costs.
    vol = close.pct_change().rolling(63, min_periods=21).std() * np.sqrt(252.0)
    month_num = pd.Series(idx.year * 12 + idx.month, index=bars.index)
    new_month = month_num != month_num.shift(1)
    monthly_vol = vol.where(new_month).ffill()
    size = (0.30 / monthly_vol).clip(lower=0.25, upper=1.0).fillna(0.5)

    level = np.where(in_window, 1.0, off_level)
    signal = pd.Series(level, index=bars.index) * size
    return signal.clip(0.0, 1.0).fillna(0.0)
