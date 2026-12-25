import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    low = bars["low"]
    ret = close.pct_change()

    # Lowest price of the latest 21 days, and of each earlier 21-day block.
    floor = low.rolling(21).min()

    # Count how many of the last five month-to-month steps had a higher floor.
    steps = []
    for k in range(5):
        newer = floor.shift(21 * k)
        older = floor.shift(21 * (k + 1))
        step = (newer > older).astype(float)
        # Neutral until there is enough history to compare.
        step = step.where(newer.notna() & older.notna(), 0.5)
        # Recent steps matter a little more than old ones.
        steps.append(step * (5 - k))
    score = sum(steps) / 15.0

    # Scale by the larger of short and medium volatility, so risk is cut
    # quickly and restored slowly.
    vol_fast = ret.rolling(21).std()
    vol_slow = ret.rolling(63).std()
    vol = np.maximum(vol_fast, vol_slow)
    scale = (0.012 / vol).clip(upper=1.0)

    target = scale * (0.15 + 0.85 * score)

    # Coarse steps keep small wiggles from generating costly turnover.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
