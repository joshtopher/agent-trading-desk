"""ghost_day_eviction: Many big investors judge risk from the last 3 months. When the market's wildest day that hurt a stock turns 3 months old, it drops off their sheet, the stock suddenly looks safer and they may buy. We hold from a week before to a week after."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    window = 63  # three months of trading days, a common risk lookback
    lead = 5     # one week either side of the day the shock is forgotten
    hurt = 2.0   # the stock lost at least twice its usual daily move

    ret = bars["close"].pct_change()
    market_size = bars["mkt_close"].pct_change().abs().fillna(0.0).to_numpy()
    usual = ret.abs().rolling(window).median()
    wounded = (ret <= -hurt * usual).to_numpy()

    position = np.zeros(len(bars))
    for t in range(len(bars)):
        for age in range(window - lead, window + lead):
            d = t - age
            if d < 0:
                break
            # day d hurt the stock and no market day since then was wilder
            if wounded[d] and market_size[d] >= market_size[d:t + 1].max():
                position[t] = 1.0
                break

    return pd.Series(position, index=bars.index)
