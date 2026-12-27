import numpy as np
import pandas as pd

SWING = 20          # window for each stock's volatility
TARGET_VOL = 0.01   # daily volatility a full position aims for


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Always hold; volatile names get smaller positions.
    vol = close.pct_change().rolling(SWING, min_periods=SWING).std()
    scale = (TARGET_VOL / vol).clip(upper=1.0)

    # Coarse steps keep small volatility drift from causing trades.
    target = scale.round(1)
    return target.fillna(0.0).clip(0.0, 1.0)
