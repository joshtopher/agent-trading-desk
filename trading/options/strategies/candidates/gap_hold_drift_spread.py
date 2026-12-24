"""gap_hold_drift_spread: A large stock-specific gap up that still holds into the close signals news the market is slow to price in.
Ride the drift for up to 10 days with a call spread, and leave early if half the gap is given back."""

import numpy as np
import pandas as pd

STRUCTURE = "bull_call_spread"
DAYS_TO_EXPIRY = 30

HOLD_DAYS = 10      # trading days to ride the drift
MIN_GAP = 0.03      # smallest market-adjusted gap worth trading
GAP_SIGMAS = 1.5    # gap must also be large next to the expected daily move
CHECK_MINUTES = 15  # decide once a day, this close to the bell


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=bars.index)
    if len(bars) == 0:
        return out.fillna(0.0)

    day = bars.index.normalize()

    # The market's open today and its last price yesterday, per row.
    mkt = bars["mkt_close"]
    by_day = mkt.groupby(day)
    mkt_open = by_day.transform("first")
    mkt_prev = by_day.last().shift(1).reindex(day).to_numpy()

    # One decision row per day: the first minute inside the final window.
    late = bars["minutes_left"] <= CHECK_MINUTES
    check = (late & (late.astype(int).groupby(day).cumsum() == 1)).to_numpy()
    rows = np.flatnonzero(check)

    close = bars["close"].to_numpy()[rows]
    day_open = bars["day_open"].to_numpy()[rows]
    prev = bars["prev_close"].to_numpy()[rows]
    iv = bars["iv"].to_numpy()[rows]
    m_open = mkt_open.to_numpy()[rows]
    m_prev = mkt_prev[rows]

    gap = day_open / prev - 1.0
    own_gap = gap - (m_open / m_prev - 1.0)
    need = np.maximum(MIN_GAP, GAP_SIGMAS * iv / np.sqrt(252.0))
    # NaN inputs compare as False, so early days never trigger.
    event = (own_gap > need) & (close > day_open)

    state = np.zeros(len(rows))
    age = HOLD_DAYS
    stop = np.inf
    for i in range(len(rows)):
        if event[i]:
            age = 0
            stop = prev[i] + 0.5 * (day_open[i] - prev[i])
        else:
            age += 1
            if close[i] < stop and age < HOLD_DAYS:
                age = HOLD_DAYS  # half the gap is gone: the idea failed
        state[i] = 1.0 if age < HOLD_DAYS else 0.0

    out.iloc[rows] = state
    return out.ffill().fillna(0.0)
