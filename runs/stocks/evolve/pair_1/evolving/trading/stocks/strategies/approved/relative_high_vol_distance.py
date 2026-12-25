import numpy as np
import pandas as pd

YEAR = 252            # high and long-volatility window
RISK_WINDOW = 63      # volatility window used for position size
RISK_TARGET = 0.25    # annual volatility that earns a full position
CORE = 0.25           # share of the position held regardless of nearness
SMOOTH = 5            # days of averaging to limit churn


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold more of a stock the better it has held up near its 52-week high.

    The stock's gap to its high, less the market's gap to its own high, is
    divided by the stock's annual volatility. Only trailing windows are used.
    """
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float)
    log_ret = np.log(close / close.shift(1))

    vol_long = log_ret.rolling(YEAR, min_periods=YEAR // 2).std() * np.sqrt(YEAR)
    vol_short = log_ret.rolling(RISK_WINDOW, min_periods=RISK_WINDOW // 2).std() * np.sqrt(YEAR)

    gap = np.log(close.rolling(YEAR, min_periods=YEAR // 2).max() / close)
    mkt_gap = np.log(market.rolling(YEAR, min_periods=YEAR // 2).max() / market)

    # Only the part of the fall that exceeds the market's counts against a stock.
    distance = (gap - mkt_gap).clip(lower=0.0) / vol_long

    # Full score at no excess gap, none at one annual sigma or more.
    nearness = (1.0 - distance).clip(0.0, 1.0)
    nearness = nearness.rolling(SMOOTH, min_periods=1).mean()

    size = (RISK_TARGET / vol_short).clip(upper=1.0)
    target = (CORE + (1.0 - CORE) * nearness) * size

    # Tenth-sized steps avoid paying costs for tiny resizes.
    return target.round(1).fillna(0.0).clip(0.0, 1.0)
