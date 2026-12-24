"""overnight_sold_day_bought_hold: Overnight and intraday moves come from different traders. A month of selling at the open but buying during the session suggests patient demand absorbing impatient supply.
Hold such stocks for a week at a time, whatever their trend or rank."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    open_ = bars["open"]
    close = bars["close"]

    # Split each day's return into the gap (prior close to open) and the session.
    overnight = np.log(open_ / close.shift(1))
    intraday = np.log(close / open_)

    overnight_month = overnight.rolling(21).sum()
    intraday_month = intraday.rolling(21).sum()

    wanted = ((overnight_month < 0) & (intraday_month > 0)).astype(float)

    # Decide once a week, on the first session of each week, to limit turnover.
    # Comparing with the previous row only, so no future dates are needed.
    dates = pd.DatetimeIndex(bars.index)
    week_start = (dates - pd.to_timedelta(dates.dayofweek, unit="D")).normalize()
    week_id = pd.Series(week_start, index=bars.index)
    first_session = week_id != week_id.shift(1)

    position = wanted.where(first_session).ffill().fillna(0.0)
    return position.clip(0.0, 1.0)
