"""Buy calls when options are cheap compared with how much the stock is actually moving.

Dropped assumption: that one dramatic price event (a sell-off, gap or market drop)
predicts the next move. Here the entry is about the price of the option: implied
volatility is low for the year while recent realized volatility is higher than it.
A mild up-trend filter picks the call side.

Decisions are made once a day, 30 minutes before the close.
"""
import numpy as np
import pandas as pd

STRUCTURE = "long_call"
DAYS_TO_EXPIRY = 21

VOL_DAYS = 10        # daily returns used for realized volatility
HOLD_DAYS = 7        # trading days a signal stays on
MAX_IV_RANK = 0.40   # options are cheap for this stock
MIN_RV_TO_IV = 1.05  # the stock moves more than the options market expects


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=bars.index)

    # First minute of each day with 30 minutes or less to go: one decision row per day.
    late = bars[bars["minutes_left"] <= 30]
    if late.empty:
        return out
    day = late.index.normalize()
    daily = late[~day.duplicated(keep="first")]

    price = daily["close"]
    returns = np.log(price / price.shift(1))
    realized = returns.rolling(VOL_DAYS).std() * np.sqrt(252.0)
    average = price.rolling(VOL_DAYS).mean()

    entry = (
        (daily["iv_rank"] <= MAX_IV_RANK)
        & (realized >= MIN_RV_TO_IV * daily["iv"])
        & (price > average)
    )

    # Stay in for HOLD_DAYS after the latest day that qualified.
    hold = entry.astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    # Each day's decision applies from its decision minute until the next one.
    return hold.reindex(bars.index).ffill().fillna(0.0)
