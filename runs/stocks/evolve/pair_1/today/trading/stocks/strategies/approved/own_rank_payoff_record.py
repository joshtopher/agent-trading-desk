"""Own rank payoff record.

The last rejected ideas relied on holding only in chosen moments or on a narrow
filter being enough to earn a return. This one stays invested at all times and
only changes size.

For each stock, measure how its 63-day peer rank has related to its return over
SPY in the following month, using only months that have already finished. Then
read today's rank through that record.
"""

import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()

    # Volatility-scaled core: smaller when the stock or the market is turbulent.
    vol = ret.rolling(63, min_periods=21).std() * math.sqrt(252)
    stock_size = (0.22 / vol).clip(upper=1.0)

    mkt_ret = mkt.pct_change()
    mkt_fast = mkt_ret.ewm(span=21, min_periods=21).std()
    mkt_slow = mkt_ret.rolling(252, min_periods=63).std()
    mkt_size = (mkt_slow / mkt_fast).clip(lower=0.5, upper=1.15).fillna(1.0)

    # Where the stock stands among its peers, centred on zero.
    standing = bars["xs_rank_63"] - 0.5

    # Outcome of the month that ends today, in units of its own risk.
    excess = np.log(close / close.shift(21)) - np.log(mkt / mkt.shift(21))
    month_risk = ret.rolling(126, min_periods=63).std() * math.sqrt(21)
    outcome = (excess / month_risk.shift(21)).clip(lower=-2.5, upper=2.5)

    # Pair each finished outcome with the rank known before it started.
    prior = standing.shift(21)
    valid = prior.notna() & outcome.notna()
    x = prior.where(valid)
    y = outcome.where(valid)

    window = 756
    need = 252
    # Raw cross-moment around the neutral rank: the average payoff per unit of
    # rank, without crediting the stock's plain average drift to the rank.
    y_dev = y - y.rolling(window, min_periods=need).mean()
    cross = (x * y_dev).rolling(window, min_periods=need).mean()
    x_power = (x * x).rolling(window, min_periods=need).mean()
    y_power = (y_dev * y_dev).rolling(window, min_periods=need).mean()

    scale = np.sqrt(x_power * y_power)
    link = cross / scale.where(scale > 1e-8)

    # Shrink the record while history is short, since overlapping months carry
    # little independent information.
    count = valid.astype(float).rolling(window, min_periods=1).sum()
    link = link * (count / (count + 252.0))

    today = standing / np.sqrt(x_power.where(x_power > 1e-8))
    score = (link * today).rolling(5, min_periods=1).mean()
    tilt = (1.0 + 2.5 * score).clip(lower=0.25, upper=1.75).fillna(1.0)

    position = 0.6 * stock_size * mkt_size * tilt
    position = position.clip(lower=0.0, upper=1.0).fillna(0.0)

    # Coarse steps avoid paying costs for tiny adjustments.
    position = (position * 20.0).round() / 20.0
    return position.astype(float)
