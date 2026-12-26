import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Once a month, give each stock half a position for being in the stronger
    half and half for the market being above its long-term average.
    Calmer stocks are held larger.

    Tunable numbers (4): 0.5 rank cut, 200-day market average,
    63-day volatility window, 0.25 volatility target.
    """
    close = bars["close"]
    mkt = bars["mkt_close"]

    leader = bars["xs_rank_126"] >= 0.5
    market_up = mkt > mkt.rolling(200).mean()

    vol = close.pct_change().rolling(63).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0).fillna(0.0)

    votes = (leader.astype(float) + market_up.astype(float)) / 2
    target = size * votes

    # Decide on the first session of each month, then hold until the next one.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)
    held = target.where(review).ffill().fillna(0.0)

    return held.clip(0.0, 1.0)
