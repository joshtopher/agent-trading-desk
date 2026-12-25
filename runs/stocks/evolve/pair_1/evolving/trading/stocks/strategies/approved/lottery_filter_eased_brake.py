import numpy as np
import pandas as pd

WINDOW = 63   # about one quarter
WEEK = 5      # number of big days averaged, and days to phase the brake in


def _top_days(returns):
    """Average of the largest daily returns in the trailing quarter."""
    return returns.rolling(WINDOW, min_periods=WINDOW).apply(
        lambda x: np.sort(x)[-WEEK:].mean(), raw=True
    )


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change().fillna(0.0)
    mkt = bars["mkt_close"].ffill()
    mkt_ret = mkt.pct_change().fillna(0.0)

    # How lottery-like the stock is compared with the market over the same days.
    mkt_max = _top_days(mkt_ret)
    ratio = _top_days(ret) / mkt_max.where(mkt_max > 0)

    # Full weight unless the stock's big days dwarf the market's (NaN = flat).
    calm = (ratio < 3.0).astype(float)

    # Move toward half weight while the market is below its long-run average.
    # The share of the last week spent below it sets how far the brake is on,
    # so a brief crossing only causes a small trade.
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    below = (mkt < mkt_avg).astype(float)
    brake = 1.0 - 0.5 * below.rolling(WEEK, min_periods=1).mean()

    return (calm * brake).clip(0.0, 1.0)
