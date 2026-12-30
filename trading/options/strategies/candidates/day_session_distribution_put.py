"""day_session_distribution_put: A stock repeatedly sold between open and close, far more than SPY, for two weeks is likely being worked out of by large holders who are not done.
Buy a put spread when this first appears with price under its 10-day average, and hold 6 days."""

import numpy as np
import pandas as pd

STRUCTURE = "bear_put_spread"
DAYS_TO_EXPIRY = 14

LOOKBACK = 10      # days of open-to-close moves that are added up
THRESHOLD = 0.6    # shortfall versus SPY, in implied 10-day moves
HOLD_DAYS = 6      # trading days the spread is held


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)

    # SPY's first price of each day
    mkt_open = bars["mkt_close"].groupby(day).transform("first")

    # one decision per day, on the first minute in the last half hour
    late = bars["minutes_left"] <= 30
    first_late = late & ~day.where(late).duplicated()
    snap = bars.loc[first_late]

    # day-session return of the stock minus that of SPY (overnight gaps left out)
    session = (snap["close"] / snap["day_open"] - 1.0) - (
        snap["mkt_close"] / mkt_open.loc[first_late] - 1.0
    )
    shortfall = session.rolling(LOOKBACK).sum()

    expected_move = snap["iv"] * np.sqrt(LOOKBACK / 252.0)
    average = snap["close"].rolling(LOOKBACK).mean()

    weak = (shortfall < -THRESHOLD * expected_move) & (snap["close"] < average)

    # act only when the condition newly appears, then hold a fixed number of days
    fresh = weak & ~weak.shift(1, fill_value=False)
    hold = fresh.astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    signal = pd.Series(np.nan, index=bars.index)
    signal.loc[first_late] = hold.to_numpy()
    return signal.ffill().fillna(0.0)
