"""Same-season relative return (return seasonality, per stock).

The last rejected ideas assumed that recent relative strength carries forward.
This one ignores recent price action. It asks only how the stock did against
SPY over the coming 21 sessions in earlier years.
"""
import numpy as np
import pandas as pd

YEAR = 252
HORIZON = 21
MAX_YEARS = 5
MIN_YEARS = 2


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    market = bars["mkt_close"]

    history = {}
    for k in range(1, MAX_YEARS + 1):
        start = YEAR * k            # window start, k years ago
        end = YEAR * k - HORIZON    # window end, still far in the past
        stock_ret = close.shift(end) / close.shift(start) - 1.0
        market_ret = market.shift(end) / market.shift(start) - 1.0
        history[k] = stock_ret - market_ret
    excess = pd.DataFrame(history, index=bars.index)

    years = excess.notna().sum(axis=1)
    mean_excess = excess.mean(axis=1)
    win_share = (excess > 0).sum(axis=1) / years.where(years > 0)

    want = (years >= MIN_YEARS) & (mean_excess > 0.01) & (win_share >= 0.66)

    # Decide once a month, on the first session of the month, to keep costs low.
    dates = pd.DatetimeIndex(bars.index)
    month_id = pd.Series(dates.year * 12 + dates.month, index=bars.index)
    new_month = month_id != month_id.shift(1)

    position = want.astype(float).where(new_month).ffill().fillna(0.0)
    return position.clip(0.0, 1.0)
