"""smooth_trend: long when price is above its smoothed trend."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    trend = bars["close"].rolling(21, center=True, min_periods=1).mean()
    return (bars["close"] > trend).astype(float)
