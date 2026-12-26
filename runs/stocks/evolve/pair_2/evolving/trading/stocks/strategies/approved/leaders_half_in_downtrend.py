import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Once a month, hold the stronger half of stocks; half size in a market downtrend.

    Tunable numbers (3): 0.5 rank cut, 200-day market average, 0.5 downtrend size.
    """
    leader = (bars["xs_rank_126"] >= 0.5).astype(float)

    # False until 200 days of history exist, so early bars stay at full size.
    downtrend = bars["mkt_close"] < bars["mkt_close"].rolling(200).mean()
    size = pd.Series(1.0, index=bars.index).mask(downtrend, 0.5)
    target = leader * size

    # Decide on the first session of each month, then hold until the next one.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)
    held = target.where(review).ffill().fillna(0.0)

    return held.clip(0.0, 1.0)
