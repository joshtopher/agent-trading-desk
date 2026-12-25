import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    mkt = bars["mkt_close"]
    market_up = mkt > mkt.rolling(200, min_periods=100).mean()

    # Half is always held; the other half follows the market trend.
    base = 0.5 + 0.5 * market_up.astype(float)

    # Inverse-volatility size, in quarter steps to limit small rebalances.
    vol = close.pct_change().rolling(40, min_periods=20).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    signal = base * size
    return signal.fillna(0.0).clip(0.0, 1.0)
