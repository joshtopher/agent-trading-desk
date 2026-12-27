import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejected ideas assumed a selective price pattern in single
    # stocks would pay enough while mostly in cash. This one holds every stock
    # broadly and only changes size by the calendar.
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
    ret = bars["close"].pct_change()
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    scale = (0.25 / vol).clip(lower=0.3, upper=1.0)
    opens = window & ~window.shift(1, fill_value=False)
    scale = scale.where(opens).ffill().fillna(0.5)

    # Market stress: SPY well under its 200-day average, or short-term
    # volatility high. Separate entry and exit levels avoid flip-flopping.
    mkt = bars["mkt_close"]
    trend = mkt / mkt.rolling(200, min_periods=100).mean() - 1.0
    mkt_vol = mkt.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252)

    stressed = False
    flags = np.zeros(len(bars), dtype=bool)
    for i, (t, v) in enumerate(zip(trend.to_numpy(), mkt_vol.to_numpy())):
        if not stressed and (t < -0.02 or v > 0.25):
            stressed = True
        elif stressed and not (t < 0.01) and not (v > 0.18):
            stressed = False
        flags[i] = stressed

    regime = pd.Series(np.where(flags, 0.35, 1.0), index=bars.index)

    signal = calendar_size * scale * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
