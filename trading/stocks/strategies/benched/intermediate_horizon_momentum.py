"""intermediate_horizon_momentum: Relative winners from 12 to 6 months ago tend to keep winning as investors absorb their news slowly; the latest 6 months are ignored on purpose.
Hold them monthly while SPY is above its 200d average, sized down when the stock is volatile."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Peer rank of the 126-day return that ended 126 days ago (months -12 to -6).
    old_rank = bars["xs_rank_126"].shift(126)

    market_ok = mkt > mkt.rolling(200, min_periods=200).mean()

    # Size toward a 25% annualised volatility, never above fully long.
    vol = close.pct_change().rolling(63, min_periods=63).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    target = size.where((old_rank >= 0.7) & market_ok, 0.0).fillna(0.0)

    # Decide on the first trading day of each month and keep that position.
    month = pd.Series(pd.DatetimeIndex(bars.index).month, index=bars.index)
    review = month != month.shift(1)

    signal = target.where(review).ffill().fillna(0.0)
    return signal.clip(0.0, 1.0)
