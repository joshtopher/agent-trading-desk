import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Hold every stock broadly; halve the size while it is in a long downtrend.
    close = bars["close"]
    average = close.rolling(200).mean()

    # Before 200 days of history the comparison is False, so size stays full.
    downtrend = close < average
    return pd.Series(np.where(downtrend, 0.5, 1.0), index=bars.index)
