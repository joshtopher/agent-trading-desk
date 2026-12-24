"""After two weeks pinned in a range far tighter than its options expect, a morning push above that range trips stops and pulls in chasers.
Buy calls about a week out, 1.5 moves away, on the tightest coil, and hold for a 30-bagger."""

import numpy as np
import pandas as pd

BET = "call"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 7
SHARE = 0.2
SELL_AT = 30
HOLD_DAYS = None


def score(days: pd.DataFrame) -> pd.Series:
    # the last 10 finished days (prev_ columns end at yesterday)
    top = days["prev_high"].rolling(10).max()
    bottom = days["prev_low"].rolling(10).min()

    # how wide that range was, compared with the 10-day move the options priced
    priced = days["iv"] * np.sqrt(10 / 252)
    tightness = (top / bottom - 1) / priced

    coiled = tightness < 1.2
    breaking_out = days["price"] > top

    # the tighter the coil, the better
    return (1.2 - tightness).where(coiled & breaking_out)
