"""market_turbulence_onset_put: Volatility clusters: when SPY's daily swings suddenly widen while it falls, more large moves tend to follow before option prices fully adjust.
Buy a 2-week put on stocks already falling harder than SPY, and hold about 5 days."""

import numpy as np
import pandas as pd

STRUCTURE = "long_put"
DAYS_TO_EXPIRY = 14


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # One reading per day: the first bar in the last 30 minutes of the session.
    late = bars.loc[bars["minutes_left"] <= 30, ["close", "mkt_close"]]
    snap = late[~late.index.normalize().duplicated(keep="first")]

    mkt = snap["mkt_close"]
    stock = snap["close"]
    sq = np.log(mkt).diff() ** 2

    # Market swings over the last 3 days against the 10 days before them.
    fast = np.sqrt(sq.rolling(3).mean())
    slow = np.sqrt(sq.shift(3).rolling(10).mean())

    mkt_move = mkt / mkt.shift(3) - 1.0
    stock_move = stock / stock.shift(3) - 1.0

    turbulent_selloff = (fast > 1.4 * slow) & (mkt_move < -0.01)
    lagging = stock_move < mkt_move
    entry = (turbulent_selloff & lagging).astype(float)

    # Onset only: the setup is true today and was not on either of the 2 days before.
    recent = entry.shift(1).rolling(2, min_periods=1).max().fillna(0.0)
    onset = entry * (1.0 - recent)

    # Hold for five sessions from the onset; repeat signals do not restart the clock.
    held = onset.rolling(5, min_periods=1).max()

    out = held.reindex(bars.index).ffill().fillna(0.0)
    return out.astype(float)
