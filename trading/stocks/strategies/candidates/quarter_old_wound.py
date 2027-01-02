"""quarter_old_wound: Many investors judge risk from the last 3 months. When a day that hurt a stock turns 3 months old, it drops off their sheet, the stock looks safer and they may buy. We hold from a week before to a week after."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    window = 63  # three months of trading days, a common risk lookback
    lead = 5     # one week either side of the day the shock is forgotten
    hurt = 2.0   # the stock lost at least twice its usual daily move

    ret = bars["close"].pct_change()
    usual = ret.abs().rolling(window).median()
    wounded = (ret <= -hurt * usual).astype(float)

    # long if any hurt day is now between window - lead and window + lead - 1 days old
    forgotten = wounded.shift(window - lead).rolling(2 * lead, min_periods=1).max()

    return pd.Series(np.where(forgotten > 0, 1.0, 0.0), index=bars.index)
