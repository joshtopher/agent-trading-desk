"""swelling_weekly_echo: A big buyer on a weekly routine leaves a footprint: the stock beats the market one Tuesday, then by even more the next Tuesday.
Buy when that louder echo is heard (any weekday), and hold one week to be there when the buyer comes back."""

import numpy as np
import pandas as pd


def generate_signals(bars):
    # How much the stock beat (or trailed) the market each day.
    edge = bars["close"].pct_change() - bars["mkt_close"].pct_change()

    # The "shout": the edge on the previous occurrence of the same weekday.
    shout = edge.groupby(bars.index.dayofweek).shift(1)

    # The "echo": the stock won that day, and wins by even more today.
    # The tiny floor only ignores floating-point dust (SPY against itself).
    louder = (shout > 1e-9) & (edge > shout)

    # Stay long for one trading week, until the buyer's next visit has passed.
    held = louder.astype(float).rolling(5, min_periods=1).max()

    return held.fillna(0.0).clip(0.0, 1.0)
