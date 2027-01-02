"""weak_close_calm_market: hold more of a stock the lower it has been closing in its
daily range, and less of everything when the market is volatile."""

import numpy as np
import pandas as pd

CLOSE_DAYS = 5      # days of close location to average
TILT = 2.0          # how strongly position responds to weak or strong closes
VOL_DAYS = 20       # market volatility window
VOL_TARGET = 0.15   # annualised market volatility above which positions shrink
MIN_TRADE = 0.2     # ignore smaller position changes to save costs


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day_range = bars["high"] - bars["low"]
    location = (bars["close"] - bars["low"]) / day_range.where(day_range > 0)
    location = location.clip(0.0, 1.0).fillna(0.5)
    recent = location.rolling(CLOSE_DAYS).mean()

    # Half invested when closes are mid-range, more when weak, less when strong.
    size = (0.5 + TILT * (0.5 - recent)).clip(0.0, 1.0)

    mkt_vol = bars["mkt_close"].pct_change().rolling(VOL_DAYS).std() * np.sqrt(252)
    calm = (VOL_TARGET / mkt_vol).clip(upper=1.0)

    target = (size * calm).fillna(0.0)

    held = []
    current = 0.0
    for want in target.to_numpy():
        if abs(want - current) >= MIN_TRADE:
            current = want
        held.append(current)

    return pd.Series(held, index=bars.index, dtype=float)
