import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Once a month, size each stock by its relative strength.

    Tunable numbers (1): 126-day rank window.
    """
    # Stronger stocks get larger positions; no rank means no position.
    target = bars["xs_rank_126"].fillna(0.0)

    # Decide on the first session of each month, then hold until the next one.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)
    held = target.where(review).ffill().fillna(0.0)

    return held.clip(0.0, 1.0)
