"""When SPY breaks down in the first half hour and keeps sliding, a jumpy stock that hasn't fallen yet still has cheap short-dated puts.
Buy puts on the biggest holdout: if the selling spreads, it catches down hard within a day or two."""

import numpy as np
import pandas as pd

BET = "put"
DISTANCE = 1.0
DAYS_TO_EXPIRY = 3
SHARE = 0.12
SELL_AT = 30
HOLD_DAYS = 2


def score(days: pd.DataFrame) -> pd.Series:
    # daily returns up to yesterday, for the stock and for SPY
    ret = days["prev_close"].pct_change(fill_method=None)
    mkt_ret = days["mkt_prev_close"].pct_change(fill_method=None)

    beta = ret.rolling(60, min_periods=40).cov(mkt_ret) / mkt_ret.rolling(60, min_periods=40).var()
    usual = ret.rolling(20, min_periods=15).std()

    # this morning, at 10:00
    move = days["price"] / days["prev_close"] - 1
    mkt_move = days["mkt_price"] / days["mkt_prev_close"] - 1

    # the market is down and still sliding since the open
    market_breaking = (mkt_move < -0.006) & (days["mkt_price"] < days["mkt_open"])

    # how far the stock has held up above what it normally does on such a morning
    lag = (move - beta * mkt_move) / usual

    # only stocks that swing more than the market and have held up better than usual
    wanted = market_breaking & (beta > 1.0) & (lag > 0) & (move < 0.01)

    return lag.where(wanted, np.nan)
