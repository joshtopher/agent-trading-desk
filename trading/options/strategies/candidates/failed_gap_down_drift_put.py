"""failed_gap_down_drift_put: A stock-specific gap down that buyers fail to repair by the close signals bad news still being sold by large holders. Buy a put spread near that close, hold up to 7 days, and drop it if the gap is reclaimed."""

import numpy as np
import pandas as pd

STRUCTURE = "bear_put_spread"
DAYS_TO_EXPIRY = 14

HOLD_DAYS = 7
GAP_SIGMAS = 1.0


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)

    # SPY's gap for each day: today's first price against yesterday's last
    spy = bars["mkt_close"].groupby(day)
    spy_open = spy.transform("first")
    spy_prev = day.map(spy.last().shift(1))
    spy_gap = spy_open / spy_prev - 1.0

    stock_gap = bars["day_open"] / bars["prev_close"] - 1.0
    daily_sigma = bars["iv"] / np.sqrt(252.0)

    # one decision per day: the first minute in the last half hour
    late = bars["minutes_left"] <= 30
    first_late = late & (late.astype(int).groupby(day).cumsum() == 1)

    trigger = (
        ((stock_gap - spy_gap) < -GAP_SIGMAS * daily_sigma)
        & (bars["close"] < bars["day_open"])
    )

    close = bars.loc[first_late, "close"].to_numpy()
    prev = bars.loc[first_late, "prev_close"].to_numpy()
    fired = trigger[first_late].to_numpy()

    state = np.zeros(len(close))
    days_left = 0
    fill_level = np.nan
    for i in range(len(close)):
        if fired[i]:
            days_left = HOLD_DAYS
            fill_level = prev[i]
        elif days_left > 0:
            days_left -= 1
            if close[i] > fill_level:
                days_left = 0
        state[i] = 1.0 if days_left > 0 else 0.0

    signal = pd.Series(np.nan, index=bars.index)
    signal[first_late] = state
    return signal.ffill().fillna(0.0)
