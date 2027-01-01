"""new_high_floor_cash_put: A fresh 5-day closing high shows buyers in control, so a sharp fall is less likely while a short put decays. Sell one only after that strength appears, and buy it back only if that strength clearly fails: a close under the 10-day closing low.

Change from the first version: the give-up level moved from the 5-day low to the 10-day low.
Hypothesis: the tighter stop bought puts back on ordinary pullbacks, locking in losses and
resting the stock for 30 days under the wash sale rule.
"""

import numpy as np
import pandas as pd

STRUCTURE = "cash_secured_put"
DAYS_TO_EXPIRY = 10

ENTRY_DAYS = 5      # closing high that starts a trade
EXIT_DAYS = 10      # closing low that ends it
MAX_HOLD_DAYS = 8   # then stand aside, so a later new high can open a fresh put


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()

    # Last price of each day; shifted so that today only sees earlier days.
    daily_close = bars["close"].groupby(day).last()
    earlier = daily_close.shift(1)
    prior_high = earlier.rolling(ENTRY_DAYS).max()
    prior_low = earlier.rolling(EXIT_DAYS).min()

    # One decision per day, at the first minute of the final hour.
    late = bars["minutes_left"].to_numpy() <= 60
    late_close = bars["close"][late]
    late_day = day[late]
    first = ~late_day.duplicated()
    times = late_close.index[first]
    prices = late_close.to_numpy()[first]
    dates = late_day[first]

    highs = prior_high.reindex(dates).to_numpy()
    lows = prior_low.reindex(dates).to_numpy()

    states = np.zeros(len(times))
    holding = False
    age = 0
    for i in range(len(times)):
        if holding:
            age += 1
            if prices[i] < lows[i] or age >= MAX_HOLD_DAYS:
                holding = False
        elif prices[i] > highs[i]:  # False while the history is still NaN
            holding = True
            age = 0
        states[i] = 1.0 if holding else 0.0

    signal = pd.Series(states, index=times).reindex(bars.index).ffill()
    return signal.fillna(0.0)
