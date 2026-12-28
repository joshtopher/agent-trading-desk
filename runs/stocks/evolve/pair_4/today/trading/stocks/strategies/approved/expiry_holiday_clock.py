import math

import numpy as np
import pandas as pd


def _nth_weekday(year, month, weekday, n):
    first = pd.Timestamp(year, month, 1)
    shift = (weekday - first.weekday()) % 7 + 7 * (n - 1)
    return first + pd.Timedelta(days=shift)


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
    return pd.Timestamp(year, month, day)


def _observed(day):
    if day.weekday() == 5:
        return day - pd.Timedelta(days=1)
    if day.weekday() == 6:
        return day + pd.Timedelta(days=1)
    return day


def _holidays(year):
    """Scheduled US market holidays, known years in advance."""
    may_end = pd.Timestamp(year, 5, 31)
    days = {
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        _easter(year) - pd.Timedelta(days=2),
        may_end - pd.Timedelta(days=may_end.weekday()),
        _observed(pd.Timestamp(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed(pd.Timestamp(year, 12, 25)),
    }
    new_year = pd.Timestamp(year, 1, 1)
    if new_year.weekday() != 5:
        days.add(_observed(new_year))
    if year >= 2022:
        days.add(_observed(pd.Timestamp(year, 6, 19)))
    return days


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    cache = {}

    def is_holiday(day):
        if day.year not in cache:
            cache[day.year] = _holidays(day.year)
        return day in cache[day.year]

    def next_weekday(day):
        day = day + pd.Timedelta(days=1)
        while day.weekday() >= 5:
            day = day + pd.Timedelta(days=1)
        return day

    def next_session(day):
        day = next_weekday(day)
        while is_holiday(day):
            day = next_weekday(day)
        return day

    level = []
    for stamp in pd.DatetimeIndex(bars.index):
        today = pd.Timestamp(stamp.year, stamp.month, stamp.day)
        # The session whose return this signal earns.
        target = next_session(today)
        friday = target + pd.Timedelta(days=4 - target.weekday())

        pre_holiday = (is_holiday(next_weekday(target))
                       or is_holiday(next_weekday(next_session(target))))

        if pre_holiday or 15 <= friday.day <= 21:
            level.append(1.0)
        elif 22 <= friday.day <= 28:
            level.append(0.4)
        else:
            level.append(0.65)

    level = pd.Series(level, index=bars.index)

    # Market stress: compare recent SPY volatility with its own usual level.
    mkt_vol = bars["mkt_close"].pct_change().rolling(20, min_periods=10).std()
    usual = mkt_vol.rolling(252, min_periods=60).median()
    mkt_scale = (usual / mkt_vol).clip(0.4, 1.0).fillna(0.8)

    # Very volatile names get less, which limits account drawdown.
    own_vol = bars["close"].pct_change().rolling(63, min_periods=20).std()
    own_scale = (0.022 / own_vol).clip(0.5, 1.0).fillna(0.7)

    # Coarse steps on the slow risk scale avoid small, costly adjustments.
    risk = ((mkt_scale * own_scale) * 5).round() / 5

    position = (level * risk).clip(0.0, 1.0)
    return position.fillna(0.0)
