"""Rank persistence: hold stocks that have repeatedly been in the better half.

Family: cross_sectional_momentum.
Dropped assumption: that episodic triggers (pullbacks, attention surges) can time
exposure well enough to pay for themselves. This uses one slow ranking measure
and risk sizing only.
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    rank = bars["xs_rank_63"]

    # Share of recent days spent in the upper half of the cross-section.
    # Unknown ranks stay unknown rather than counting as losses.
    leader = (rank > 0.5).astype(float).where(rank.notna())
    persistence = leader.rolling(189, min_periods=42).mean().fillna(0.5)

    # Nothing below 30% of days, full weight from 70% upward.
    membership = ((persistence - 0.3) / 0.4).clip(0.0, 1.0)

    # Slow per-stock risk sizing.
    stock_vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    stock_size = (0.28 / stock_vol).clip(upper=1.0)

    # Market turbulence brake, to limit drawdown.
    mkt_vol = bars["mkt_close"].pct_change().ewm(span=20, min_periods=10).std() * np.sqrt(252)
    market_size = (0.15 / mkt_vol).clip(lower=0.35, upper=1.0)

    target = (membership * stock_size * market_size).fillna(0.0)

    # Trade only when the target moves materially, to keep costs low.
    held = 0.0
    out = np.zeros(len(target))
    for i, value in enumerate(target.to_numpy()):
        if abs(value - held) >= 0.15 or (value == 0.0 and held > 0.0):
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
