import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Once a month, hold the stronger half of stocks at full size,
    but only while the market is above its long-term average.

    Tunable numbers (2): 0.5 rank cut, 200-day market average.
    """
    mkt = bars["mkt_close"]

    leader = bars["xs_rank_126"] >= 0.5
    market_up = mkt > mkt.rolling(200).mean()

    target = (leader & market_up).astype(float)

    # Decide on the first session of each month, then hold until the next one.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)
    held = target.where(review).ffill().fillna(0.0)

    return held.clip(0.0, 1.0)
