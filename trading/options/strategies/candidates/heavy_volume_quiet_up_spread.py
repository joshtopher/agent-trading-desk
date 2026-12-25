"""heavy_volume_quiet_up_spread: Unusually heavy volume on a modestly up day draws new attention and buyers to a stock, which tends to drift up over the next week or two without a price jump. A bull call spread fits that moderate, capped rise."""

import numpy as np
import pandas as pd

STRUCTURE = "bull_call_spread"
DAYS_TO_EXPIRY = 30

BASE_DAYS = 10      # prior days used for "normal" volume
HOLD_DAYS = 10      # trading days to hold (BASE_DAYS + HOLD_DAYS stays within 20)
SURGE = 1.4         # volume multiple that counts as unusual
MAX_MOVE = 1.5      # largest up move, in implied daily moves


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    late = bars["minutes_left"] <= 20

    # Volume traded so far today, known at each minute.
    cum_volume = bars["volume"].groupby(day).cumsum()

    # One decision row per day: the first minute in the last 20 minutes.
    first = late & (late.astype(int).groupby(day).cumsum() == 1)

    days = day.unique()
    snap = pd.DataFrame(
        {
            "volume": cum_volume[first].to_numpy(),
            "close": bars.loc[first, "close"].to_numpy(),
            "prev_close": bars.loc[first, "prev_close"].to_numpy(),
            "iv": bars.loc[first, "iv"].to_numpy(),
        },
        index=day[first.to_numpy()],
    ).reindex(days)

    normal = snap["volume"].shift(1).rolling(BASE_DAYS, min_periods=8).median()
    surge = snap["volume"] > SURGE * normal

    move = snap["close"] / snap["prev_close"] - 1.0
    implied_day = snap["iv"] / np.sqrt(252.0)
    quiet_up = (move > 0) & (move < MAX_MOVE * implied_day)

    # Monthly option expiry inflates volume mechanically, so ignore it.
    expiry_friday = pd.Series(
        (days.dayofweek == 4) & (days.day >= 15) & (days.day <= 21), index=days
    )

    entry = surge & quiet_up & ~expiry_friday

    # Hold for the full drift window; a new signal restarts it.
    # No price stop: the spread's cost already limits the loss.
    held = entry.astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    # Before the decision minute use yesterday's state, afterwards today's.
    after = held.reindex(day).to_numpy()
    before = held.shift(1).reindex(day).to_numpy()
    signal = np.where(late.to_numpy(), after, before)

    return pd.Series(signal, index=bars.index).fillna(0.0)
