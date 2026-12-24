"""turn_of_month_cash_put: Month-end and month-start money flows tend to support stocks while a short put loses time value.
Sell a cash-secured put late in the month, unless the stock is in a deep slide, and hold through the first week."""

import numpy as np
import pandas as pd

STRUCTURE = "cash_secured_put"
DAYS_TO_EXPIRY = 10


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = np.asarray(bars.index.day)
    close = bars["close"]

    # Skip stocks in a deep slide: more than 12% under their 20-day high.
    high_20d = close.rolling(7800, min_periods=1950).max()
    steady = (close >= 0.88 * high_20d).to_numpy()

    # Enter in the last two hours of a session late in the month.
    late_in_day = (bars["minutes_left"] <= 120).to_numpy()
    start = (day >= 23) & late_in_day & steady
    # Be out once the first week of the new month has passed.
    stop = (day > 7) & (day < 23)

    state = pd.Series(np.nan, index=bars.index)
    state[start] = 1.0
    state[stop] = 0.0
    return state.ffill().fillna(0.0)
