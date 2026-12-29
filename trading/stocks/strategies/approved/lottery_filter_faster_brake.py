"""lottery_filter_faster_brake: Avoid stocks whose biggest recent days dwarf the market's, and hold half weight while the market is below its 100-day average.
A shorter average should restore full weight sooner after a bear market. This is untested."""

import numpy as np
import pandas as pd


def _top_days(returns):
    """Average of the 5 largest daily returns in the trailing 63 days."""
    return returns.rolling(63, min_periods=63).apply(
        lambda x: np.sort(x)[-5:].mean(), raw=True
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

    # Half weight while the market is below its medium-run average.
    mkt_avg = mkt.rolling(100, min_periods=100).mean()
    brake = pd.Series(np.where(mkt < mkt_avg, 0.5, 1.0), index=bars.index)

    return (calm * brake).clip(0.0, 1.0)
