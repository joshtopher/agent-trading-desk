import numpy as np
import pandas as pd

HIGH_WINDOW = 126    # half-year closing high used as the anchor
VOL_WINDOW = 63      # quarter of volatility for position sizing
FULL_WITHIN = 0.25   # full score within this many annual sigmas of the high
CORE = 0.15          # holding kept even when far from the high
RISK_TARGET = 0.25   # annual volatility aimed for per stock

YEAR = 252           # trading days, a calendar convention
WEEK = 5             # trading days, a calendar convention


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold more of a stock the nearer it is to its 6-month closing high.

    The gap to the high is divided by the stock's own annual volatility, so a
    10% gap counts as far for a calm stock and near for a wild one.
    Only trailing windows are used.
    """
    close = bars["close"].astype(float)
    log_ret = np.log(close / close.shift(1))

    # One year of returns scales the distance; a shorter window sizes risk.
    vol_long = log_ret.rolling(YEAR, min_periods=YEAR // 2).std() * np.sqrt(YEAR)
    vol_short = (
        log_ret.rolling(VOL_WINDOW, min_periods=VOL_WINDOW // 2).std() * np.sqrt(YEAR)
    )

    high = close.rolling(HIGH_WINDOW, min_periods=HIGH_WINDOW // 2).max()
    distance = np.log(high / close) / vol_long

    # No score beyond one annual sigma below the high.
    nearness = ((1.0 - distance) / (1.0 - FULL_WITHIN)).clip(0.0, 1.0)
    # A week of averaging limits churn around the thresholds.
    nearness = nearness.rolling(WEEK, min_periods=1).mean()

    size = (RISK_TARGET / vol_short).clip(upper=1.0)

    target = (CORE + (1.0 - CORE) * nearness) * size

    # Steps of one tenth avoid paying costs for tiny resizes.
    target = (target * 10).round() / 10

    return target.fillna(0.0).clip(0.0, 1.0)
