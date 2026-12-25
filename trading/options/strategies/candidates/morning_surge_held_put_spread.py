"""morning_surge_held_put_spread: A first hour far stronger than SPY that still holds at 3 PM points to real buyers who are not done, so the stock is unlikely to fall soon. Sell a put spread below it and hold 5 days for time decay."""

import numpy as np
import pandas as pd

STRUCTURE = "bull_put_spread"
DAYS_TO_EXPIRY = 10


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index
    day = idx.normalize()
    minute = pd.Series(idx.hour * 60 + idx.minute, index=idx)
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Price of the stock and SPY at 10:30, only visible from 10:30 onward
    after_first_hour = minute >= 630
    morning = close.where(after_first_hour).groupby(day).transform("first").where(after_first_hour)
    mkt_morning = mkt.where(after_first_hour).groupby(day).transform("first").where(after_first_hour)
    mkt_open = mkt.groupby(day).transform("first")

    stock_move = morning / bars["day_open"] - 1.0
    excess = stock_move - (mkt_morning / mkt_open - 1.0)
    daily_sigma = bars["iv"] / np.sqrt(252.0)

    # Judge once a day, at the first bar from 3 PM
    late = minute >= 900
    first_late = late & (late.astype(int).groupby(day).cumsum() == 1)

    # "Far stronger": the lead over SPY is most of a normal full day's move
    trigger = (
        first_late
        & (excess > 0.8 * daily_sigma)
        & (stock_move > 0)
        & (close >= morning)
    ).astype(float)

    # Hold from the trigger until 3 PM five trading days later
    daily = trigger.groupby(day).max()
    recent = daily.shift(1).rolling(4, min_periods=1).max().fillna(0.0)
    fifth = daily.shift(5).fillna(0.0)

    recent_m = pd.Series(recent.reindex(day).to_numpy(), index=idx)
    fifth_m = pd.Series(fifth.reindex(day).to_numpy(), index=idx)
    today = trigger.groupby(day).cummax()

    hold = (recent_m > 0) | ((fifth_m > 0) & (minute < 900)) | (today > 0)
    return hold.astype(float)
