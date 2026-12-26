"""overhead_supply_call_spread: When a stock bounces back up to just below the average price paid over the past month, underwater holders sell to break even, capping the rally.
Sell a call spread into that overhead supply and hold about a week while time value decays."""

import numpy as np
import pandas as pd

STRUCTURE = "bear_call_spread"
DAYS_TO_EXPIRY = 10

HOLD_DAYS = 6


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)
    close = bars["close"]
    volume = bars["volume"].astype(float)
    dollars = close * volume

    # Totals from completed days only (shifted), plus today's running totals
    daily_dollars = dollars.groupby(day).sum()
    daily_volume = volume.groupby(day).sum()
    daily_close = close.groupby(day).last()

    past_dollars = daily_dollars.rolling(19, min_periods=15).sum().shift(1)
    past_volume = daily_volume.rolling(19, min_periods=15).sum().shift(1)

    total_dollars = day.map(past_dollars) + dollars.groupby(day).cumsum()
    total_volume = day.map(past_volume) + volume.groupby(day).cumsum()
    cost_basis = total_dollars / total_volume.replace(0, np.nan)

    close_3 = day.map(daily_close.shift(3))

    week_move = bars["iv"] * np.sqrt(5 / 252)
    three_day_move = bars["iv"] * np.sqrt(3 / 252)

    room = cost_basis / close - 1.0
    bounce = close / close_3 - 1.0

    # Price has rallied back up to just under the average holder's cost
    entry = (room > 0) & (room < 0.6 * week_move) & (bounce > 0.5 * three_day_move)
    # The supply was absorbed: price is clearly through the cost level
    broken = -room > 0.6 * week_move

    # One decision per day, 30 minutes before the close
    late = bars["minutes_left"] <= 30
    decision_times = day[late].drop_duplicates().index

    entry_d = entry.loc[decision_times].to_numpy()
    broken_d = broken.loc[decision_times].to_numpy()

    state = np.zeros(len(decision_times))
    held = -1
    for i in range(len(decision_times)):
        if held < 0:
            if entry_d[i]:
                held = 0
                state[i] = 1.0
        else:
            held += 1
            if held >= HOLD_DAYS or broken_d[i]:
                held = -1
            else:
                state[i] = 1.0

    signal = pd.Series(np.nan, index=bars.index)
    signal.loc[decision_times] = state
    return signal.ffill().fillna(0.0)
