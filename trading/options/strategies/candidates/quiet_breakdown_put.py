"""quiet_breakdown_put: A fresh close below the 10-day low, in a weak market and before options turn expensive, often starts further selling as holders cut risk.
Buy a 3-week put near the close and hold up to 5 days, leaving early if the stock recovers its 5-day average."""

import numpy as np
import pandas as pd

STRUCTURE = "long_put"
DAYS_TO_EXPIRY = 21

LOW_DAYS = 10
EXIT_AVG_DAYS = 5
MAX_HOLD_DAYS = 5
MAX_IV_RANK = 0.65
DECIDE_MINUTES_LEFT = 20


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)

    # Full-day closes; every use below is shifted so only finished days are seen.
    daily = bars[["close", "mkt_close"]].groupby(day.values).last()
    prior_low = daily["close"].shift(1).rolling(LOW_DAYS).min()
    exit_sum = daily["close"].shift(1).rolling(EXIT_AVG_DAYS - 1).sum()
    mkt_sum = daily["mkt_close"].shift(1).rolling(LOW_DAYS - 1).sum()
    # Was yesterday's close already a breakdown? Only the first one counts.
    was_below = (daily["close"] < prior_low).shift(1, fill_value=False)

    # One decision per day: the first minute close to the bell.
    late = bars["minutes_left"] <= DECIDE_MINUTES_LEFT
    decide = late & (late.astype(int).groupby(day.values).cumsum() == 1)
    rows = bars.loc[decide]
    d = day.loc[decide].values

    price = rows["close"].to_numpy(dtype=float)
    mkt = rows["mkt_close"].to_numpy(dtype=float)
    low = prior_low.reindex(d).to_numpy(dtype=float)
    exit_avg = (exit_sum.reindex(d).to_numpy(dtype=float) + price) / EXIT_AVG_DAYS
    mkt_avg = (mkt_sum.reindex(d).to_numpy(dtype=float) + mkt) / LOW_DAYS
    fresh = ~was_below.reindex(d).to_numpy(dtype=bool)
    iv_rank = rows["iv_rank"].to_numpy(dtype=float)

    entry = (price < low) & fresh & (mkt < mkt_avg) & (iv_rank < MAX_IV_RANK)

    state = np.zeros(len(rows))
    holding = False
    held = 0
    for i in range(len(rows)):
        if holding:
            held += 1
            if held >= MAX_HOLD_DAYS or price[i] > exit_avg[i]:
                holding = False
        elif entry[i]:
            holding = True
            held = 0
        state[i] = 1.0 if holding else 0.0

    signal = pd.Series(np.nan, index=bars.index)
    signal.loc[decide] = state
    return signal.ffill().fillna(0.0)
