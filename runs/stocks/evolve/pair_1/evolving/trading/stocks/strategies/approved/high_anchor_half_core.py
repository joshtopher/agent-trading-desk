import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold a half core in every stock, more the nearer it is to its 52-week high.

    The gap to the high is divided by the stock's own annual volatility, so a
    10% gap counts as far for a calm stock and near for a wild one.
    Only trailing windows are used.
    """
    year = 252        # high and long-volatility window
    vol_window = 63   # recent volatility, for position sizing
    target_vol = 0.25
    core = 0.5        # held regardless of distance to the high
    smooth = 5        # days of averaging to limit churn

    close = bars["close"].astype(float)
    log_ret = np.log(close / close.shift(1))

    vol_long = log_ret.rolling(year, min_periods=year // 2).std() * np.sqrt(year)
    vol_short = log_ret.rolling(vol_window, min_periods=vol_window // 2).std() * np.sqrt(year)

    high = close.rolling(year, min_periods=year // 2).max()
    distance = np.log(high / close) / vol_long

    # Falls linearly from 1 at the high to 0 one annual sigma below it.
    nearness = (1.0 - distance).clip(0.0, 1.0)
    nearness = nearness.rolling(smooth, min_periods=1).mean()

    size = (target_vol / vol_short).clip(upper=1.0)
    target = (core + (1.0 - core) * nearness) * size

    # Tenth-sized steps avoid paying costs for tiny resizes.
    return target.round(1).fillna(0.0).clip(0.0, 1.0)
