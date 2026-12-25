import numpy as np
import pandas as pd

LONG = 200         # trend and stock volatility window
TARGET_VOL = 0.25  # annualised volatility that earns a full position
STEPS = 4          # position increments, to limit small trades


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    half = LONG // 2

    # Slow inverse-volatility size.
    stock_vol = close.pct_change().rolling(LONG, min_periods=half).std() * np.sqrt(252)
    size = (TARGET_VOL / stock_vol).clip(upper=1.0)

    # Long-trend gate.
    trend = (close > close.rolling(LONG, min_periods=half).mean()).astype(float)

    position = (size * trend * STEPS).round() / STEPS

    return position.fillna(0.0).clip(0.0, 1.0)
