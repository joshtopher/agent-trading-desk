"""Frog-in-the-pan momentum: favour gains that arrived gradually.

The shared assumption dropped from recent rejects: that short-term entry timing
(dips, calendar windows) pays after costs while mostly flat. This stays invested
and changes size slowly.
"""
import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ret = close.pct_change()

    # Formation window: about one year, ending one month ago.
    start = close.shift(252)
    start = start.fillna(close.shift(126))  # shorter window early in the history
    past = close.shift(21) / start - 1.0

    # Share of up days minus share of down days: the breadth of the move in time.
    day_sign = np.sign(ret)
    breadth = day_sign.rolling(231, min_periods=105).mean().shift(21)

    # Gradual winners get the most; jumpy winners a core holding.
    winner_size = 0.40 + 0.60 * (breadth / 0.08).clip(0.0, 1.0)
    # Losers that fell steadily tend to keep falling; those hit by a few jumps less so.
    loser_size = pd.Series(np.where(breadth > 0.0, 0.35, 0.10), index=bars.index)
    conviction = winner_size.where(past > 0.0, loser_size)

    # Before enough history exists, hold a modest core.
    conviction = conviction.where(past.notna() & breadth.notna(), 0.40)

    vol = ret.rolling(63, min_periods=20).std()
    risk_size = (0.018 / vol).clip(0.0, 1.0)

    target = (conviction * risk_size).fillna(0.0).clip(0.0, 1.0)

    # Trade only on material changes, to keep costs low. Uses past values only.
    held = 0.0
    out = []
    for value in target.to_numpy():
        if math.isfinite(value):
            if abs(value - held) >= 0.12 or (value == 0.0 and held > 0.0):
                held = float(value)
        out.append(held)

    return pd.Series(out, index=bars.index, dtype=float)
