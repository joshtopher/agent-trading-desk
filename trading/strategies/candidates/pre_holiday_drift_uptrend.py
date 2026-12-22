"""pre_holiday_drift_uptrend: Stocks have tended to drift up in the sessions before exchange holidays, as short sellers cover and selling pressure thins.
Hold only for the last 3 sessions before a scheduled NYSE holiday, when the stock and SPY are both above their 100d SMAs."""

import numpy as np
import pandas as pd


def _nth_weekday(year, month, weekday, n):
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (weekday - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 7 * (n - 1))


def _easter(year):
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * l) // 433
    month = (h + l - 7 * m + 90) // 25
    day = (h + l - 7 * m + 33 * month + 19) % 32
    return pd.Timestamp(year=year, month=month, day=day)


def _observed(day):
    if day.weekday() == 5:
        return day - pd.Timedelta(days=1)
    if day.weekday() == 6:
        return day + pd.Timedelta(days=1)
    return day


def _holidays(year):
    """Scheduled NYSE holidays, known from fixed calendar rules years ahead."""
    days = [
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        _easter(year) - pd.Timedelta(days=2),
        _nth_weekday(year, 6, 0, 1) - pd.Timedelta(days=7),
        _observed(pd.Timestamp(year=year, month=7, day=4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed(pd.Timestamp(year=year, month=12, day=25)),
    ]
    new_year = pd.Timestamp(year=year, month=1, day=1)
    # NYSE does not close on Dec 31 when New Year's Day falls on a Saturday
    if new_year.weekday() != 5:
        days.append(_observed(new_year))
    if year >= 2022:
        days.append(_observed(pd.Timestamp(year=year, month=6, day=19)))
    return days


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    dates = pd.DatetimeIndex(bars.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    days = dates.values.astype("datetime64[D]")

    holidays = []
    if len(dates) > 0:
        for year in range(dates.year.min(), dates.year.max() + 2):
            holidays.extend(_holidays(int(year)))
    hol = np.sort(np.array([h.to_datetime64() for h in holidays], dtype="datetime64[D]"))

    window = np.zeros(len(days), dtype=bool)
    if len(days) > 0:
        nxt = hol[np.searchsorted(hol, days, side="right")]
        # weekdays strictly between today and the next holiday
        between = np.busday_count(days + np.timedelta64(1, "D"), nxt)
        # tomorrow is one of the last 3 sessions before the holiday
        window = (between >= 1) & (between <= 3)

    close = bars["close"]
    mkt = bars["mkt_close"]
    uptrend = close > close.rolling(100, min_periods=100).mean()
    market_ok = mkt > mkt.rolling(100, min_periods=100).mean()

    signal = pd.Series(window, index=bars.index) & uptrend & market_ok
    return signal.astype(float)
