import numpy as np
import pandas as pd

VOL_DAYS = 20       # about one month of market returns
TARGET_VOL = 0.15   # roughly the market's long-run annual volatility


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Fully invested in calm markets, scaled down as SPY's recent volatility rises.
    # Uses only closes up to and including day t.
    returns = bars["mkt_close"].pct_change()
    vol = returns.rolling(VOL_DAYS).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=1.0)

    # Quarter steps avoid small daily trades.
    size = (size * 4).round() / 4

    return size.fillna(0.0).clip(0.0, 1.0)
