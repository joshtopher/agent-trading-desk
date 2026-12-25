import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold more of a stock the nearer it is to its 52-week closing high.

    The gap to the high is divided by the stock's own annual volatility, so a
    10% gap counts as far for a calm stock and near for a wild one.
    Only trailing windows are used.
    """
    window = 252   # one year, for both the high and the volatility
    near = 0.25    # full holding within this many annual sigmas of the high
    far = 1.0      # only the core holding beyond this many
    smooth = 5     # one week of averaging to limit churn
    core = 0.15    # always held, so sharp rebounds are not missed entirely

    close = bars["close"].astype(float)
    log_ret = np.log(close / close.shift(1))

    vol = log_ret.rolling(window, min_periods=window // 2).std() * np.sqrt(window)
    high = close.rolling(window, min_periods=window // 2).max()
    distance = np.log(high / close) / vol.replace(0.0, np.nan)

    nearness = ((far - distance) / (far - near)).clip(0.0, 1.0)
    nearness = nearness.rolling(smooth, min_periods=1).mean()

    target = core + (1.0 - core) * nearness

    # Coarse steps avoid paying costs for tiny resizes.
    target = (target * 10).round() / 10

    # Stay flat until there is enough history to measure volatility.
    target = target.where(vol.notna(), 0.0)

    return target.fillna(0.0).clip(0.0, 1.0)
