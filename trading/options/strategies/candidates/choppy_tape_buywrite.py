"""choppy_tape_buywrite: A covered call earns most when a stock travels a lot but gets nowhere. Write one after two weeks of back-and-forth trading with no net progress, and leave once a one-way trend starts."""

import numpy as np
import pandas as pd

STRUCTURE = "covered_call"
DAYS_TO_EXPIRY = 14


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Earlier ideas assumed a price pattern forecasts direction. This one does not:
    # it only asks for a sideways, choppy stock, where the call premium is the profit.
    late = bars.loc[bars["minutes_left"] <= 30, ["close", "iv_rank"]]
    # one decision per day, at the first row of the last half hour
    first = ~late.index.normalize().duplicated()
    daily = late[first]

    close = daily["close"]
    # efficiency ratio: net 10-day move divided by the total of the daily moves
    net = (close - close.shift(10)).abs()
    path = close.diff().abs().rolling(10).sum()
    ratio = net / path.replace(0, np.nan)

    # enter when the stock is going nowhere and no unusual event is being priced in
    enter = (ratio < 0.2) & (daily["iv_rank"] < 0.8)
    # leave once the moves start lining up in one direction
    leave = ratio > 0.5

    state = pd.Series(np.nan, index=daily.index)
    state[enter] = 1.0
    state[leave] = 0.0
    state = state.ffill().fillna(0.0)

    signal = state.reindex(bars.index).ffill().fillna(0.0)
    return signal.astype(float)
