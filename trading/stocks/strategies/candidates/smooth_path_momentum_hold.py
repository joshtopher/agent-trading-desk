"""smooth_path_momentum_hold: Gains built from many small up days draw less attention than jumpy ones, so they tend to persist (frog-in-the-pan momentum).
Hold 6-month winners whose up days clearly outnumber down days, in stock and market uptrends; size by volatility at entry."""

import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Path smoothness over ~6 months, skipping the latest week (short-term reversal).
    past_return = close.shift(5) / close.shift(131) - 1.0
    up_share = (ret > 0).astype(float).rolling(126).mean()
    down_share = (ret < 0).astype(float).rolling(126).mean()
    smoothness = (up_share - down_share).shift(5)

    stock_up = close > close.rolling(200).mean()
    market = bars["mkt_close"]
    market_up = market > market.rolling(200).mean()
    rank = bars["xs_rank_126"]

    enter = (
        (past_return > 0)
        & (smoothness >= 0.10)
        & (rank >= 0.6)
        & stock_up
        & market_up
    )
    # Looser exit thresholds than entry, to avoid churning around the cutoffs.
    leave = (
        (past_return <= 0)
        | (smoothness < 0.04)
        | (rank < 0.4)
        | ~stock_up
        | ~market_up
    )

    vol = ret.rolling(60).std() * math.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)

    enter_values = enter.to_numpy()
    leave_values = leave.to_numpy()
    size_values = size.to_numpy()

    position = np.zeros(len(bars))
    held = 0.0
    for i in range(len(bars)):
        if held > 0.0:
            if leave_values[i]:
                held = 0.0
        elif enter_values[i] and np.isfinite(size_values[i]):
            held = float(size_values[i])
        position[i] = held

    return pd.Series(position, index=bars.index)
