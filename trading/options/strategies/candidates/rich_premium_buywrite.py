"""rich_premium_buywrite: A covered call pays when the premium exceeds the stock's real movement and the shares don't slide. Write one when IV is above 10-day realized vol and price holds its 10-day average; hold about two weeks, but give up if the shares drop 5%."""

import numpy as np
import pandas as pd

STRUCTURE = "covered_call"
DAYS_TO_EXPIRY = 10


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()

    # Daily statistics built only from completed earlier days
    daily_close = bars["close"].groupby(day).last()
    prior = daily_close.shift(1)
    realized = np.log(prior).diff().rolling(9).std() * np.sqrt(252)
    average = prior.rolling(10).mean()

    realized_row = pd.Series(realized.reindex(day).to_numpy(), index=bars.index)
    average_row = pd.Series(average.reindex(day).to_numpy(), index=bars.index)

    # Fixed two-week cycles, counted from a Monday
    monday = day - pd.to_timedelta(day.dayofweek, unit="D")
    weeks = np.asarray((monday - pd.Timestamp("1970-01-05", tz=day.tz)).days) // 7
    cycle = weeks // 2
    first_week = (weeks % 2) == 0

    # One check per day, about an hour after the open
    late = bars["minutes_left"] <= 330
    check = late & (late.astype(int).groupby(day).cumsum() == 1)

    rich = bars["iv"] > realized_row            # premium pays more than recent movement
    holding_up = bars["close"] >= average_row   # shares are not sliding

    entry = check & rich & holding_up & first_week
    entry_count = entry.astype(int).groupby(cycle).cumsum()
    entered = entry_count > 0

    # Give up if the shares are 5% under where this cycle's position was opened
    first_entry = entry & (entry_count == 1)
    entry_price = bars["close"].where(first_entry).groupby(cycle).ffill()
    dropped = check & (bars["close"] < 0.95 * entry_price)
    stopped = dropped.astype(int).groupby(cycle).cummax().astype(bool)

    # Step aside late on the second Friday so the next cycle can open again
    done = (~first_week) & np.asarray(day.dayofweek == 4) & (bars["minutes_left"] <= 60).to_numpy()

    signal = entered & ~stopped & ~pd.Series(done, index=bars.index)
    return signal.astype(float)
