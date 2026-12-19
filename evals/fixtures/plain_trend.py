"""trend_100: long while the close is above its 100-day average."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    average = bars["close"].rolling(100).mean()
    return (bars["close"] > average).astype(float)
