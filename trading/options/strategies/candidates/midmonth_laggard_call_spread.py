"""midmonth_laggard_call_spread: Month-turn money flows fade by mid-month, and a stock already below its recent average has little reason to rally hard then.
Sell a call spread on such laggards between the 6th and 14th, close it once the stock is no longer a laggard, and at the latest before the next month-turn bid."""

import numpy as np
import pandas as pd

STRUCTURE = "bear_call_spread"
DAYS_TO_EXPIRY = 14

# The average uses only the last AVERAGE_DAYS daily closes, well inside the
# 20 days of history the live program loads.
AVERAGE_DAYS = 8


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    dates = bars.index.normalize()

    # Yesterday's close for each day, and the average of the last AVERAGE_DAYS
    # daily closes (all known before today opens).
    prior_close = bars["prev_close"].groupby(dates).first()
    average = prior_close.rolling(AVERAGE_DAYS, min_periods=AVERAGE_DAYS).mean()

    # Decide once a day, on the first minute within the last 45 minutes.
    late = (bars["minutes_left"] <= 45).to_numpy()
    late_rows = np.flatnonzero(late)
    late_dates = dates[late_rows]
    first = ~late_dates.duplicated()
    rows = late_rows[first]
    days = late_dates[first]

    price = bars["close"].to_numpy()[rows]
    avg = average.reindex(days).to_numpy()

    decisions = np.zeros(len(rows))
    holding = False
    month = None
    for i, day in enumerate(days):
        key = (day.year, day.month)
        if key != month:
            month = key
            holding = False

        if day.day >= 22 or np.isnan(avg[i]):
            holding = False
        elif holding:
            # Give up once the stock is no longer below its average.
            if price[i] > avg[i]:
                holding = False
        elif 6 <= day.day <= 14 and price[i] < avg[i] * 0.99:
            holding = True

        decisions[i] = 1.0 if holding else 0.0

    signal = np.full(len(bars), np.nan)
    signal[rows] = decisions
    return pd.Series(signal, index=bars.index).ffill().fillna(0.0)
