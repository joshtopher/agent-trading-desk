"""volume_churn_straddle: Two days of unusually heavy volume with little net price change shows buyers and sellers fighting over new information; when one side gives up, the stock moves. Buy a 30-day straddle, if IV is not high, and hold 10 days."""

import numpy as np
import pandas as pd

STRUCTURE = "straddle"
DAYS_TO_EXPIRY = 30

HOLD_DAYS = 10         # trading days the straddle is kept: time for one side to give up
BASE_DAYS = 10         # days that define normal volume
VOLUME_RATIO = 1.2     # last 2 days' volume vs normal
MOVE_FRACTION = 0.6    # net 2-day move vs what IV implied
MAX_IV_RANK = 0.7      # skip when options are already expensive


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    late = bars["minutes_left"] <= 30

    # Each day is measured only up to 30 minutes before the close, so the
    # decision made then uses nothing later, and days compare like for like.
    early = bars["minutes_left"] >= 30
    seen = bars[early]
    seen_day = seen.index.normalize()
    days = pd.DatetimeIndex(day.unique())

    volume = seen["volume"].groupby(seen_day).sum().reindex(days)
    price = seen["close"].groupby(seen_day).last().reindex(days)
    iv = bars["iv"].groupby(day).first().reindex(days)
    iv_rank = bars["iv_rank"].groupby(day).first().reindex(days)

    recent = volume.rolling(2).mean()
    normal = volume.shift(2).rolling(BASE_DAYS).median()
    heavy = recent > VOLUME_RATIO * normal

    move = (price / price.shift(2) - 1.0).abs()
    implied = iv * np.sqrt(2.0 / 252.0)
    stuck = move < MOVE_FRACTION * implied

    entry = (heavy & stuck & (iv_rank < MAX_IV_RANK)).astype(float)
    held = entry.rolling(HOLD_DAYS, min_periods=1).max()
    held_before = held.shift(1).fillna(0.0)

    now = held.reindex(day).to_numpy()
    before = held_before.reindex(day).to_numpy()
    signal = np.where(late.to_numpy(), now, before)
    return pd.Series(signal, index=bars.index).fillna(0.0)
