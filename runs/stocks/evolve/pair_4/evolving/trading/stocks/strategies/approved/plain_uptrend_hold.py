import numpy as np
import pandas as pd

TREND_WINDOW = 200   # long-term uptrend average


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Long while the stock is above its long-term average, otherwise flat.
    # The average is NaN during warm-up, which compares as False (flat).
    uptrend = close > close.rolling(TREND_WINDOW).mean()
    return uptrend.astype(float)
