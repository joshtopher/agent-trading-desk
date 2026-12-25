import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold more of a stock the nearer it is to its 52-week closing high.

    The gap to the high is divided by the stock's own annual volatility, so a
    10% gap counts as far for a calm stock and near for a wild one.
    Only trailing windows are used.
    """
    close = bars["close"].astype(float)
    log_ret = np.log(close / close.shift(1))

    # Long-window volatility scales the distance; shorter window sizes risk.
    vol_long = log_ret.rolling(252, min_periods=126).std() * np.sqrt(252)
    vol_short = log_ret.rolling(63, min_periods=42).std() * np.sqrt(252)

    high = close.rolling(252, min_periods=126).max()
    distance = np.log(high / close) / vol_long.clip(lower=0.10)

    # Full score within 0.25 annual sigmas of the high, none beyond 1.0.
    nearness = ((1.0 - distance) / 0.75).clip(0.0, 1.0)
    # A week of averaging limits churn around the thresholds.
    nearness = nearness.rolling(5, min_periods=1).mean()

    size = (0.25 / vol_short.clip(lower=0.05)).clip(upper=1.0)

    # Small core holding so that sharp rebounds are not missed entirely.
    target = (0.15 + 0.85 * nearness) * size

    # Coarse steps avoid paying costs for tiny resizes.
    target = (target * 10).round() / 10

    return target.fillna(0.0).clip(0.0, 1.0)
