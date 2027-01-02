"""event_premium_call_spread: Shares earn a premium for carrying scheduled event risk such as reports. IV rising while the stock has not fallen flags an upcoming event rather than fear. Hold a call spread into it: capped cost, and the short call offsets much of the IV drop."""

import numpy as np
import pandas as pd

STRUCTURE = "bull_call_spread"
DAYS_TO_EXPIRY = 45  # well beyond the hold, so time decay takes less before the exit

RAMP_DAYS = 10       # window over which implied volatility must have risen
IV_RAMP = 1.05       # IV at least 5% higher than at the start of the window
HOLD_DAYS = 10       # trading days: about two weeks, then give up


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()

    # Both columns are fixed before the day starts (yesterday's IV and close),
    # so the first row of each day holds nothing from the future.
    daily = bars[["iv", "prev_close"]].groupby(day).first()

    ramp = daily["iv"] / daily["iv"].shift(RAMP_DAYS)
    move = daily["prev_close"] / daily["prev_close"].shift(RAMP_DAYS) - 1.0

    # As the thesis says: IV is up and the stock has not fallen.
    cond = ((ramp >= IV_RAMP) & (move >= 0.0)).astype(float)

    # Only the first day of a ramp opens a position.
    fresh = ((cond == 1.0) & (cond.shift(1) != 1.0)).astype(float)
    held = fresh.rolling(HOLD_DAYS, min_periods=1).max()

    today = held.reindex(day).to_numpy()
    yesterday = held.shift(1).fillna(0.0).reindex(day).to_numpy()

    # Change position only from 10:00, after the wide quotes at the open.
    signal = np.where(bars["minutes_left"].to_numpy() <= 360, today, yesterday)

    return pd.Series(signal, index=bars.index, dtype=float).fillna(0.0)
