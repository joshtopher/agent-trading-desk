"""Skip the weak season (return seasonality, per stock).

Hold the stock by default. Step aside for a month only when, over the coming
21 sessions in earlier years, it lagged SPY on average. With no history there
is no evidence against the stock, so it is held.
"""
import pandas as pd

YEAR = 252
HORIZON = 21
MAX_YEARS = 5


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
    mean_excess = pd.DataFrame(history, index=bars.index).mean(axis=1)

    # A missing average compares as False, so the stock is held.
    want = ~(mean_excess < 0.0)

    # Decide once a month, on the first session of the month, to keep costs low.
    dates = pd.DatetimeIndex(bars.index)
    month_id = pd.Series(dates.year * 12 + dates.month, index=bars.index)
    new_month = month_id != month_id.shift(1)

    position = want.astype(float).where(new_month).ffill().fillna(0.0)
    return position.clip(0.0, 1.0)
