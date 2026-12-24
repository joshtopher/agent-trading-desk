"""smooth_climb_cheap_call: A steady two-week climb with few pullbacks, while IV is not high for the year, tends to persist, and calm trends leave calls cheap.
Buy a 3-week call near the close and hold until the price drops under its 10-day average, or 10 days."""

import numpy as np
import pandas as pd

STRUCTURE = "long_call"
DAYS_TO_EXPIRY = 21

LOOKBACK = 10      # days used to measure the climb, and the average that ends it
SMOOTH = 0.5       # net move / total day-to-day travel
MAX_IV_RANK = 0.6  # only buy when options are not expensive
MAX_HOLD = 10      # trading days


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    day_codes, days = pd.factorize(day)
    n_days = len(days)

    # last close of every day; only days BEFORE the decision day are ever read
    daily_close = bars["close"].groupby(day_codes).last().to_numpy(dtype=float)

    # one decision per day: the first minute in the last half hour
    late = bars["minutes_left"].to_numpy() <= 30
    late_pos = np.flatnonzero(late)
    decision_days, first = np.unique(day_codes[late_pos], return_index=True)
    decision_pos = late_pos[first]

    close = bars["close"].to_numpy(dtype=float)
    iv_rank = bars["iv_rank"].to_numpy(dtype=float)

    state = np.full(n_days, np.nan)
    holding = False
    armed = True
    held = 0

    for d, pos in zip(decision_days, decision_pos):
        if d < LOOKBACK:
            state[d] = 0.0
            continue
        price = close[pos]
        path = np.append(daily_close[d - LOOKBACK:d], price)
        travel = np.abs(np.diff(path)).sum()
        smooth = (path[-1] - path[0]) / travel if travel > 0 else 0.0
        average = daily_close[d - LOOKBACK:d].mean()

        trending = smooth >= SMOOTH and price > average
        if not trending:
            armed = True

        if holding:
            held += 1
            if price < average or held >= MAX_HOLD:
                holding = False
        elif armed and trending and iv_rank[pos] <= MAX_IV_RANK:
            holding = True
            armed = False
            held = 0

        state[d] = 1.0 if holding else 0.0

    # before today's decision minute, keep yesterday's state
    daily_state = pd.Series(state).ffill().fillna(0.0).to_numpy()
    previous = np.concatenate(([0.0], daily_state[:-1]))

    decided = np.zeros(len(bars), dtype=bool)
    for d, pos in zip(decision_days, decision_pos):
        end = np.searchsorted(day_codes, d, side="right")
        decided[pos:end] = True

    signal = np.where(decided, daily_state[day_codes], previous[day_codes])
    return pd.Series(signal, index=bars.index, dtype=float)
