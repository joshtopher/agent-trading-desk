"""market_laggard_call_ceiling: A stock trailing SPY by a large, volatility-scaled margin over 10 days has its own sellers, so strong rallies are unlikely soon. Sell a 2-week call spread while it stays below its 10-day average."""

import numpy as np
import pandas as pd

STRUCTURE = "bear_call_spread"
DAYS_TO_EXPIRY = 14


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # One decision per day: the first minute in the last half hour of trading.
    day = pd.Series(bars.index.normalize(), index=bars.index)
    late = bars["minutes_left"] <= 30
    first_late = late & (late.astype(int).groupby(day).cumsum() == 1)
    d = bars.loc[first_late, ["close", "mkt_close", "iv"]]

    # 10-day return of the stock minus that of the market.
    stock_ret = d["close"] / d["close"].shift(10) - 1.0
    mkt_ret = d["mkt_close"] / d["mkt_close"].shift(10) - 1.0
    relative = stock_ret - mkt_ret

    # Size of an ordinary 10-day move implied by the options market.
    expected = d["iv"] * np.sqrt(10.0 / 252.0)

    lagging = relative < -0.6 * expected
    below_avg = d["close"] < d["close"].rolling(10).mean()

    # Low-priced stocks have strikes too coarse for a narrow spread.
    tradable = d["close"] >= 20.0

    # Open on a lag; hold until price recovers its average.
    want = pd.Series(np.nan, index=d.index)
    want[lagging & below_avg & tradable] = 1.0
    want[~below_avg] = 0.0
    # The limit keeps the total lookback within 20 trading days.
    want = want.ffill(limit=9).fillna(0.0)

    signal = pd.Series(np.nan, index=bars.index)
    signal.loc[want.index] = want.values
    return signal.ffill().fillna(0.0)
