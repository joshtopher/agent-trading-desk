"""A huge up day on heavy volume is real news that big buyers need weeks to finish acting on, while options priced after it expect calm again.
Put half the money on far calls, only on the rare outsized surprise that still holds the next morning."""

import numpy as np
import pandas as pd

BET = "call"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 21
SHARE = 0.5
SELL_AT = 30
HOLD_DAYS = 10


def score(days: pd.DataFrame) -> pd.Series:
    # Yesterday's move, close to close.
    close_before = days["prev_close"].shift(1)
    jump = days["prev_close"] / close_before - 1.0

    # Size of that move against the one-day move priced BEFORE the news.
    priced_day = days["iv"].shift(1) / np.sqrt(252.0)
    surprise = jump / priced_day

    # Yesterday's volume against the 20 days before it.
    usual_volume = days["prev_volume"].shift(1).rolling(20, min_periods=15).mean()
    busy = days["prev_volume"] / usual_volume

    # The news still holds this morning: no give-back by 10:00.
    holding = days["price"] >= days["prev_close"]

    signal = (surprise > 3.0) & (busy > 2.0) & holding
    return surprise.where(signal, np.nan)
