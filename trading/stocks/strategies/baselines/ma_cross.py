"""Baseline: long when the 20-day average closes above the 50-day average."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    fast = bars["close"].rolling(20).mean()
    slow = bars["close"].rolling(50).mean()
    return (fast > slow).astype(float)
