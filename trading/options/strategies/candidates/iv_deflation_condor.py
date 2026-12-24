"""iv_deflation_condor: When IV has just dropped sharply from its 10-day high, the feared event is over but options still carry some premium and IV tends to keep easing. Sell a 3-week condor for about 8 days; leave early if the stock breaks out."""

import numpy as np
import pandas as pd
import math

STRUCTURE = "iron_condor"
DAYS_TO_EXPIRY = 21

PEAK_DAYS = 10      # window for the recent IV high
DROP = 0.90         # IV must fall to 90% of that high
HOLD_DAYS = 8       # trading days held
BREAK = 1.0         # exit if price moves a full expected move (about the sold strikes)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)
    late = bars["minutes_left"] <= 60

    days = pd.Index(day.unique())
    iv = bars["iv"].groupby(day).first().reindex(days)
    # price at the daily decision time (one hour before the close)
    price = bars.loc[late, "close"].groupby(day[late]).first().reindex(days)

    ratio = iv / iv.rolling(PEAK_DAYS, min_periods=PEAK_DAYS).max()
    event = ((ratio <= DROP) & (ratio.shift(1) > DROP)).to_numpy()

    p = price.to_numpy(dtype=float)
    v = iv.to_numpy(dtype=float)
    n = len(days)
    state = np.zeros(n)

    for i in range(n):
        for lag in range(HOLD_DAYS):
            j = i - lag
            if j < 0:
                break
            if not event[j] or not np.isfinite(p[j]):
                continue
            # expected move of the sold options over their life
            limit = BREAK * v[j] * math.sqrt(DAYS_TO_EXPIRY / 365.0)
            path = p[j:i + 1]
            path = path[np.isfinite(path)]
            if np.all(np.abs(path / p[j] - 1.0) <= limit):
                state[i] = 1.0
            break

    state = pd.Series(state, index=days)
    today = day.map(state)
    before = day.map(state.shift(1).fillna(0.0))
    signal = np.where(late.to_numpy(), today.to_numpy(), before.to_numpy())
    return pd.Series(signal, index=bars.index, dtype=float)
