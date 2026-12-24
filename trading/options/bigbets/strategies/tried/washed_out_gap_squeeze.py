"""A beaten-down stock is crowded with shorts and short of owners. When it suddenly trades above all of yesterday's range on heavy volume, both must chase it.
Buy far calls about a week out and hold for the rare runaway."""

import numpy as np
import pandas as pd

# Change from the last run (not yet run on the training data):
# - 52 of 65 bets ended worth nothing. "Heavy volume" at 1.2 times usual let in
#   fairly ordinary mornings, so it is now 1.5 times. This should mean fewer,
#   stronger breakouts; check that the bet count stays near 50.
# - Entry is otherwise the same, as are the position, holding period and sell target.

BET = "call"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 7
SHARE = 0.2
SELL_AT = 30
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # Washed out: yesterday's close is well below its 60-day high.
    high_close = days["prev_close"].rolling(60, min_periods=40).max()
    washed_out = days["prev_close"] <= 0.85 * high_close

    # The turn: at 10:00 it trades above all of yesterday's range.
    breakout = days["price"] > days["prev_high"]

    # Forced buying shows up as heavy first-half-hour volume (compared with earlier days only).
    usual_volume = days["volume"].shift(1).rolling(20, min_periods=15).mean()
    rel_volume = days["volume"] / usual_volume
    busy = rel_volume >= 1.5

    signal = washed_out & breakout & busy
    return rel_volume.where(signal, np.nan)
