import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Once a month, hold every stock except the weakest quarter, at full size.

    Tunable numbers (1): 0.25 rank cut.
    """
    target = (bars["xs_rank_126"] >= 0.25).astype(float)

    # Decide on the first session of each month, then hold until the next one.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)
    held = target.where(review).ffill().fillna(0.0)

    return held.clip(0.0, 1.0)
