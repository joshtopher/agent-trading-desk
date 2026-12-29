"""Liquidity depth withdrawal.

Premise: the last rejected ideas assumed that a slow per-stock trait (resilience,
rising attention, no lottery jumps) picks which stocks will earn more. This
strategy drops that. It does not rank or select stocks; it only asks whether
each stock's own market is currently deep enough to be worth holding.

Price impact = daily true range (as a fraction of price) per dollar traded.
A high reading compared with the stock's own past year means less depth.
"""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev_close = close.shift(1)

    true_high = np.maximum(bars["high"], prev_close)
    true_low = np.minimum(bars["low"], prev_close)
    true_range = (true_high - true_low) / prev_close

    dollar_volume = close * bars["volume"]

    # Log price impact; zero range or volume is treated as missing.
    impact = np.log(true_range.where(true_range > 0)) - np.log(
        dollar_volume.where(dollar_volume > 0)
    )

    # Two-week median ignores a single odd day (holiday, index rebalance).
    recent = impact.rolling(10, min_periods=7).median()

    # Where today's depth sits within this stock's own past year (causal).
    pct = recent.rolling(252, min_periods=126).rank(pct=True)

    # Fully held up to the 60th percentile, flat from the 90th upward.
    target = ((0.90 - pct) / 0.30).clip(0.0, 1.0)

    # Not enough history yet: hold half.
    target = target.fillna(0.5)

    # Smooth, then move in quarter steps to limit turnover and costs.
    smooth = target.ewm(span=5, adjust=False).mean()
    stepped = (smooth * 4).round() / 4

    # Keep some cash on the whole account to contain drawdowns.
    return (0.85 * stepped).clip(0.0, 1.0).rename("signal")
