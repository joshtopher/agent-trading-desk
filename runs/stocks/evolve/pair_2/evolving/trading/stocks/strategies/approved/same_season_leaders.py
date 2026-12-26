import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Same-season return persistence, reviewed on the first session of each month.

    For each of the past 1 to 3 years, measure the stock's return in excess of
    SPY over the 21 sessions that followed this point in that year. Hold the
    stock if the average is positive. With no prior year yet, hold half.
    """
    close = bars["close"]
    ret = close.pct_change()
    excess = ret - bars["mkt_close"].pct_change()

    window = 21
    year = 252
    # At day t, shift(year * k - window) gives the sum over
    # t - year*k + 1 .. t - year*k + window, which is entirely in the past.
    past = pd.concat(
        [excess.rolling(window).sum().shift(year * k - window) for k in (1, 2, 3)],
        axis=1,
    )
    season = past.mean(axis=1)  # average of whichever years exist

    vol = ret.rolling(63, min_periods=42).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    weight = pd.Series(0.0, index=bars.index)
    weight[season > 0] = 1.0
    weight[season.isna()] = 0.5

    target = weight * size

    month = pd.Series(pd.DatetimeIndex(bars.index).to_period("M").astype(str), index=bars.index)
    review = month != month.shift(1)

    held = target.fillna(0.0).where(review).ffill().fillna(0.0)
    return held.clip(0.0, 1.0)
