"""sold_into_gap_up_put: A big stock-specific gap up that is mostly sold off by 3:30 shows large holders using good news to get out, and that selling often lasts for days.
Buy a 2-week put and hold 5 trading days."""

import numpy as np
import pandas as pd

STRUCTURE = "long_put"
DAYS_TO_EXPIRY = 14

HOLD_DAYS = 5        # trading days held after the signal day
GAP_SIGMAS = 0.5     # gap beyond SPY's, in implied daily moves
GIVE_BACK = 0.5      # share of the gap that must be lost by late day
CHECK_MINUTES = 30   # judge the day this many minutes before the close


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(pd.factorize(bars.index.normalize())[0], index=bars.index)
    new_day = day != day.shift(1)

    # SPY's gap: today's first minute against yesterday's last minute
    mkt = bars["mkt_close"]
    mkt_first = mkt.where(new_day).ffill()
    mkt_prev = mkt.shift(1).where(new_day).ffill()
    mkt_gap = mkt_first / mkt_prev - 1.0

    gap = bars["day_open"] / bars["prev_close"] - 1.0
    daily_move = bars["iv"] / np.sqrt(252.0)

    # one check per day, at the first minute inside the closing window
    left = bars["minutes_left"]
    check = (left <= CHECK_MINUTES) & ((left.shift(1) > CHECK_MINUTES) | new_day)

    big_gap = (gap > 0) & ((gap - mkt_gap) >= GAP_SIGMAS * daily_move)
    keep_level = bars["day_open"] - GIVE_BACK * (bars["day_open"] - bars["prev_close"])
    sold_off = bars["close"] <= keep_level

    trigger = check & big_gap & sold_off

    # hold from the signal until the late check HOLD_DAYS trading days later
    signal_day = day.where(trigger).ffill()
    age = day - signal_day
    in_window = (age < HOLD_DAYS) | ((age == HOLD_DAYS) & (left > CHECK_MINUTES))

    return in_window.astype(float)
