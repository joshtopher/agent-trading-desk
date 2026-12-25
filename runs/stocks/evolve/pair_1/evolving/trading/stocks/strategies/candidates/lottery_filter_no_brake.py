import numpy as np
import pandas as pd


def _top_days(returns):
    """Average of the 5 largest daily returns in the trailing 63 days."""
    return returns.rolling(63, min_periods=63).apply(
        lambda x: np.sort(x)[-5:].mean(), raw=True
    )


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change().fillna(0.0)
    mkt_ret = bars["mkt_close"].ffill().pct_change().fillna(0.0)

    # How lottery-like the stock is compared with the market over the same days.
    mkt_max = _top_days(mkt_ret)
    ratio = _top_days(ret) / mkt_max.where(mkt_max > 0)

    # Full weight unless the stock's big days dwarf the market's (NaN = flat).
    return (ratio < 3.0).astype(float)
