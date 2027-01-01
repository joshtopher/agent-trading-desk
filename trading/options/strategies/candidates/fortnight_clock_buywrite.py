"""fortnight_clock_buywrite: Income comes from time decay, not from reading price patterns: write 2-week covered calls on a fixed fortnightly clock, with no direction forecast.
Only write when IV is high enough that the premium is worth well more than the trading cost."""

import numpy as np
import pandas as pd

STRUCTURE = "covered_call"
DAYS_TO_EXPIRY = 11

# Dropped premise: that a recent price or volume pattern predicts the next move.
# Here the calendar alone decides when to write; IV only decides whether the
# premium is large enough to be worth the trading cost.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index
    dates = idx.tz_localize(None) if idx.tz is not None else idx
    # Whole days since a fixed Monday, cut into 14-day blocks
    days = np.asarray((dates.normalize() - pd.Timestamp("1970-01-05")).days)
    block = days // 14
    day_in_block = days % 14
    minute = np.asarray(idx.hour) * 60 + np.asarray(idx.minute)
    left = bars["minutes_left"].to_numpy()

    # Skip the first half hour of the block; flatten late on the second Friday
    eligible = (day_in_block <= 11)
    eligible &= ~((day_in_block == 0) & (minute < 600))
    eligible &= ~((day_in_block == 11) & (left <= 30))

    # Premium worth selling, and shares cheap enough to own 100 of
    ok = (bars["iv"] >= 0.24) & (bars["close"] < 60.0)
    at_entry = pd.Series(np.where(eligible, ok.to_numpy().astype(float), np.nan), index=idx)
    # Decide once, at the first eligible minute of the block, and keep that choice
    held = at_entry.groupby(block).transform("first")

    signal = np.where(eligible, held.to_numpy(), 0.0)
    return pd.Series(np.nan_to_num(signal), index=idx)
