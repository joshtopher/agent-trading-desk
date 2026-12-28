import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # The stock's own long trend
    sma_long = close.rolling(200, min_periods=120).mean()
    uptrend = (close > sma_long) & (sma_long > sma_long.shift(20))

    # Jumpy stocks get less size
    ann_vol = close.pct_change().rolling(60, min_periods=40).std() * np.sqrt(252.0)
    vol_scale = (0.20 / ann_vol).clip(upper=1.0)

    # Size is set when the uptrend starts and held until it ends, to limit turnover
    start = uptrend & ~uptrend.shift(1, fill_value=False)
    size = vol_scale.where(start).ffill()

    return size.where(uptrend, 0.0).fillna(0.0).clip(0.0, 1.0)
