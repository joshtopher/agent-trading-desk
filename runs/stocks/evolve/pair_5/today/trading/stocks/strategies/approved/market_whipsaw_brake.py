"""Market whipsaw brake.

Premise: the ORDER of the market's daily returns carries information about risk,
separate from their size or direction. When each day tends to undo the one before
more than usual, liquidity providers are demanding a bigger price for absorbing
flow. No per-stock screen or forecast is used: every stock is owned, and a
stock's long-run volatility only sets its fixed-risk position size.

Dropped assumption from recent rejections: that a per-stock trait can pick which
names are safer or better to hold.
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    mkt = np.log(bars["mkt_close"].astype(float))
    r = mkt.diff()

    # Lag-1 autocorrelation of SPY daily returns (zero-mean form, bounded -1..1).
    # Exponential weights avoid jumps when a large day leaves a fixed window.
    cross = (r * r.shift(1)).ewm(span=42, min_periods=42).mean()
    var = (r * r).ewm(span=42, min_periods=42).mean()
    persistence = cross / var.replace(0.0, np.nan)

    # Where today's value sits within the market's own past three years.
    pct = persistence.rolling(756, min_periods=126).rank(pct=True)

    # Flat in the most whipsawing 10% of readings, full above the 40th percentile.
    gate = ((pct - 0.10) / 0.30).clip(0.0, 1.0)
    gate = gate.rolling(5, min_periods=1).mean()
    # Before there is enough history to judge, hold half.
    gate = gate.where(pct.notna(), 0.5)

    # Slow risk sizing: wild names get less money. One-year window, so this is
    # not volatility timing.
    stock_r = bars["close"].astype(float).pct_change()
    vol = stock_r.rolling(252, min_periods=63).std() * np.sqrt(252)
    size = (0.24 / vol.replace(0.0, np.nan)).clip(0.25, 1.0).fillna(0.5)

    # Coarse steps keep turnover and costs low.
    target = (gate * size * 8.0).round() / 8.0
    return target.fillna(0.0).clip(0.0, 1.0)
