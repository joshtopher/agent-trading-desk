"""opex_week_uptrend: Monthly options-expiration week (week of the third Friday) has historically carried positive drift from dealer hedging and rebalancing flows.
Hold from the prior Friday close through Thursday close of that week, only while close is above its 200d SMA."""

import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    idx = pd.DatetimeIndex(bars.index)
    sma200 = close.rolling(200).mean()
    uptrend = (close > sma200).to_numpy()

    dow = idx.dayofweek.to_numpy()
    # Friday of the current calendar week
    fri_this = idx + pd.to_timedelta(4 - dow, unit="D")
    in_this = (fri_this.day >= 15) & (fri_this.day <= 21)
    # signal on a Friday sets position for the following Monday (next week's opex week)
    fri_next = idx + pd.to_timedelta(7, unit="D")
    in_next = (fri_next.day >= 15) & (fri_next.day <= 21)

    opex = ((dow <= 3) & in_this) | ((dow == 4) & in_next)
    sig = np.where(opex & uptrend, 1.0, 0.0)
    return pd.Series(sig, index=bars.index, dtype=float)
