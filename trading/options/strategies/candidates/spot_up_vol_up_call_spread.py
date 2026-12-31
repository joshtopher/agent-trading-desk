"""spot_up_vol_up_call_spread: When a stock rallies over a week and its IV rises too (unusual), call buyers are chasing and calls are overpriced. Sell a call spread near the close; skip big IV ramps that point to a dated event."""

import math

import numpy as np
import pandas as pd

STRUCTURE = "bear_call_spread"
DAYS_TO_EXPIRY = 14


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # One decision per day: the first minute within the last half hour.
    late = bars[bars["minutes_left"] <= 30]
    snap = late.groupby(late.index.normalize()).head(1)

    price = snap["close"]
    iv = snap["iv"]

    # Week's rally, measured against the move the options market expected.
    week_move = price / price.shift(5) - 1.0
    expected = iv.shift(5) * math.sqrt(5.0 / 252.0)
    rallied = week_move > 0.5 * expected

    # IV rose alongside the price, but not so much that a known event is likely.
    iv_change = iv / iv.shift(5)
    chased = (iv_change > 1.0) & (iv_change < 1.25)

    # The spread needs room between its strikes: with a tiny expected dollar
    # move the listed strikes are too coarse and the fill prices unreliable.
    dollar_move = price * iv * math.sqrt(DAYS_TO_EXPIRY / 365.0)
    roomy = dollar_move > 2.0

    trigger = (rallied & chased & roomy).astype(float)

    # Stay in for about seven trading days after the latest trigger.
    hold = trigger.rolling(7, min_periods=1).max()

    signal = hold.reindex(bars.index).ffill().fillna(0.0)
    return signal.astype(float)
