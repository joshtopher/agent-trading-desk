import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)
    days = idx.values.astype("datetime64[D]")
    months = days.astype("datetime64[M]")
    month_start = months.astype("datetime64[D]")
    next_month_start = (months + 1).astype("datetime64[D]")

    # Weekday counts come from the date itself, never from later rows.
    # left: weekdays remaining in the month after today
    left = np.busday_count(days + 1, next_month_start)
    # nth: today's position among the month's weekdays (1 = first)
    nth = np.busday_count(month_start, days + 1)

    # Position set today earns tomorrow's return: this covers roughly the
    # last four sessions of a month and the first three of the next.
    in_window = pd.Series((left <= 4) | (nth <= 2), index=bars.index)

    # Market trend with a 2% band to avoid flipping back and forth
    mkt = bars["mkt_close"]
    ratio = mkt / mkt.rolling(200, min_periods=100).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[ratio > 1.01] = 1.0
    state[ratio < 0.99] = 0.0
    uptrend = state.ffill().fillna(0.0) > 0.5

    # Volatility sizing, frozen for each monthly cycle so it adds no turnover.
    # A cycle starts shortly before month end and runs to the next one.
    vol = bars["close"].pct_change().rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (0.30 / vol).clip(upper=1.0).fillna(0.0)
    cycle = (days + 7).astype("datetime64[M]").astype(int)
    size = size.groupby(cycle).transform("first")

    # Full tilt in the window when the market is healthy, a small core outside
    # it, and only a reduced window trade in downtrends.
    target = pd.Series(0.0, index=bars.index)
    target[uptrend & in_window] = 1.0
    target[uptrend & ~in_window] = 0.25
    target[~uptrend & in_window] = 0.35

    return (target * size).clip(0.0, 1.0).fillna(0.0)
