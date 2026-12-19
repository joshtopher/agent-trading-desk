"""Baseline: always fully long."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=bars.index)
