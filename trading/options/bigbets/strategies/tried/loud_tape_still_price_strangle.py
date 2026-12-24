"""Heavy early trading while the price barely moves and options are cheap means positions are being built before news.
Buy a call and a put about a week or more out on the loudest such stock, and let whichever way it breaks run."""

import numpy as np
import pandas as pd

# Loud tape, still price: unusual first half hour volume, no price move yet,
# and options that are cheap for this stock. Bet on both directions.

BET = "both"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 8
SHARE = 0.25
SELL_AT = 25
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # Today's first half hour volume against the usual first half hour (past rows only).
    usual = days["volume"].shift(1).rolling(20, min_periods=15).median()
    loud = days["volume"] / usual.where(usual > 0)

    # How far the price has moved since yesterday, in expected one-day moves.
    day_move = days["iv"] / np.sqrt(252.0)
    moved = (days["price"] / days["prev_close"] - 1.0).abs() / day_move.where(day_move > 0)

    cheap = days["iv_rank"] <= 0.3
    signal = (loud >= 1.8) & (moved <= 0.5) & cheap

    # Loudest stock first.
    return loud.where(signal, np.nan)
