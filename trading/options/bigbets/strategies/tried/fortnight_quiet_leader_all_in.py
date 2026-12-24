"""A steady climber whose options price in little movement can run well past what was priced, as fresh money arrives at the start and middle of each month.
Put half the money on one call, twice a month at most, on the best trend per unit of priced risk, and let winners run to 12x."""

import numpy as np
import pandas as pd

BET = "call"
DISTANCE = 1.0
DAYS_TO_EXPIRY = 14
SHARE = 0.5
SELL_AT = 12
# Give up after one trading week, so a call that hasn't moved can still be sold
# for something instead of being held until it expires.
HOLD_DAYS = 5


def score(days: pd.DataFrame) -> pd.Series:
    # Bet days: the first trading day of each half month (at most two a month).
    dates = pd.DatetimeIndex(pd.to_datetime(days.index))
    half = pd.Series(
        dates.year * 24 + dates.month * 2 + (dates.day > 15).astype(int),
        index=days.index,
    )
    bet_day = half != half.shift(1)

    # Trend over about three months, measured against what the options expect.
    momentum = days["price"] / days["prev_close"].shift(60) - 1.0
    priced = days["iv"] * np.sqrt(60.0 / 252.0)
    strength = momentum / priced.where(priced > 0)

    signal = bet_day & (momentum > 0)
    return strength.where(signal, np.nan)
