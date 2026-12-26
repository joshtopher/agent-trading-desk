"""intraday_calm_premium_condor: A condor pays when implied movement exceeds what the stock then does. Sell when IV is well above realized volatility from 30-minute and overnight moves, but not so far above, or rising, that an event is likely pending."""

import numpy as np
import pandas as pd

STRUCTURE = "iron_condor"
DAYS_TO_EXPIRY = 14

RV_DAYS = 10          # full past days used to measure realized volatility
MIN_RATIO = 1.20      # options must price clearly more movement than seen
MAX_RATIO = 1.90      # a much larger gap usually means a known event is coming
MAX_HOLD = 8          # trading days
BREACH = 0.75         # leave if price travels this share of the expected move


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)

    # Realized variance per day: 30-minute moves plus the overnight gap.
    pos = day.groupby(day).cumcount()
    is_last = day != day.shift(-1)
    sample = bars.loc[(pos % 30 == 29) | is_last, ["close", "day_open"]]
    sday = day.loc[sample.index]
    prior = sample["close"].groupby(sday).shift(1).fillna(sample["day_open"])
    intraday_var = (np.log(sample["close"] / prior) ** 2).groupby(sday).sum()

    first = bars.groupby(day)[["day_open", "prev_close"]].first()
    overnight_var = np.log(first["day_open"] / first["prev_close"]) ** 2
    total_var = intraday_var + overnight_var.fillna(0.0)

    # Only completed days (shifted by one), so nothing from later today is used.
    rv = np.sqrt(total_var.shift(1).rolling(RV_DAYS).mean() * 252.0)

    # One decision a day, at the first minute in the last hour.
    late = bars.loc[bars["minutes_left"] <= 60, ["close", "iv"]]
    lday = day.loc[late.index]
    decide = late[~lday.duplicated()]
    dates = day.loc[decide.index]

    price = decide["close"].to_numpy(dtype=float)
    iv = decide["iv"].to_numpy(dtype=float)
    rv_now = rv.reindex(dates.to_numpy()).to_numpy(dtype=float)
    iv_before = pd.Series(iv).shift(5).to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = iv / rv_now
    enter = (ratio >= MIN_RATIO) & (ratio <= MAX_RATIO) & (iv <= iv_before * 1.02)

    state = np.zeros(len(decide))
    holding = False
    entry_price = 0.0
    limit = 0.0
    held = 0
    for i in range(len(decide)):
        if holding:
            held += 1
            if held >= MAX_HOLD or abs(price[i] / entry_price - 1.0) > limit:
                holding = False
        elif enter[i]:
            holding = True
            held = 0
            entry_price = price[i]
            limit = BREACH * iv[i] * np.sqrt(DAYS_TO_EXPIRY / 365.0)
        state[i] = 1.0 if holding else 0.0

    signal = pd.Series(np.nan, index=bars.index)
    signal.loc[decide.index] = state
    return signal.ffill().fillna(0.0)
