import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Once a month, hold every stock, calmer ones larger, but only while
    the market is above its long-term average.

    Tunable numbers (3): 200-day market average, 63-day volatility window,
    0.25 volatility target.
    """
    close = bars["close"]
    mkt = bars["mkt_close"]

    market_up = mkt > mkt.rolling(200).mean()

    vol = close.pct_change().rolling(63).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0).fillna(0.0)

    target = size.where(market_up, 0.0)

    # Decide on the first session of each month, then hold until the next one.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)
    held = target.where(review).ffill().fillna(0.0)

    return held.clip(0.0, 1.0)
