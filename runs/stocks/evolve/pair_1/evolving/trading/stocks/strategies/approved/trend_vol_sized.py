import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Market state: full exposure in an uptrend, reduced otherwise.
    mkt = bars["mkt_close"]
    market_up = mkt > mkt.rolling(200, min_periods=100).mean()
    base = pd.Series(np.where(market_up, 1.0, 0.3), index=bars.index)

    # Inverse-volatility size, in coarse steps to limit small costly rebalances.
    vol = close.pct_change().rolling(42, min_periods=21).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    signal = base * size
    return signal.fillna(0.0).clip(0.0, 1.0)
