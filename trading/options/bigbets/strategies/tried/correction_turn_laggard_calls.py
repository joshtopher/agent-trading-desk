"""In a market pullback, the first strong morning can start a weeks-long relief rally, and the most crushed stocks rip hardest as shorts cover.
Buy far calls two to three weeks out on the deepest laggard that is turning up too, and hold for a 25-bagger."""

import numpy as np
import pandas as pd

BET = "call"
DISTANCE = 2.0
DAYS_TO_EXPIRY = 14
SHARE = 0.2
SELL_AT = 25
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # the market is in a pullback: at least 2% under its highest close of the last 40 days
    mkt_high = days["mkt_prev_close"].rolling(40, min_periods=20).max()
    pullback = days["mkt_prev_close"] / mkt_high - 1 < -0.02

    # and this is a strong morning
    turn = days["mkt_price"] > days["mkt_prev_close"] * 1.003

    # how far this stock has fallen, measured against how much it usually moves
    stock_high = days["prev_close"].rolling(40, min_periods=20).max()
    fall = 1 - days["prev_close"] / stock_high
    depth = fall / days["iv"].where(days["iv"] > 0)

    # the stock is turning up with the market
    joining = days["price"] > days["prev_close"]

    wanted = pullback & turn & joining
    return depth.where(wanted, np.nan)
