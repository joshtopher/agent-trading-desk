import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Inverse-volatility size.
    stock_vol = close.pct_change().rolling(42).std() * np.sqrt(252)
    size = (0.25 / stock_vol).clip(upper=1.0)

    # Long-trend gate: invested above the average, flat below it.
    trend = (close > close.rolling(150, min_periods=100).mean()).astype(float)

    raw = size * trend

    # Smooth, then use coarse steps to limit turnover and costs.
    smooth = raw.ewm(span=5, adjust=False).mean()
    position = (smooth * 4).round() / 4

    return position.fillna(0.0).clip(0.0, 1.0)
