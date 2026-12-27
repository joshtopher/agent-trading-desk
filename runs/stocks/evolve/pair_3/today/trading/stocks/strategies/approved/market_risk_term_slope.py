"""Market risk term slope.

Dropped premise (shared by the last rejected ideas): that a fixed tilt from a
calendar date or a stock's past habit is enough, whatever is happening to risk now.
Here the size follows the DIRECTION of market risk: short-run SPY volatility
against its own half-year volatility. No price trend, no entry event.
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float).ffill()

    mkt_ret = market.pct_change()
    short_vol = np.sqrt((mkt_ret ** 2).ewm(span=15, min_periods=10).mean())
    long_vol = np.sqrt((mkt_ret ** 2).rolling(126, min_periods=63).mean())
    slope = short_vol / long_vol.replace(0.0, np.nan)

    # 1.0 when risk is clearly fading, 0.0 when it is clearly building.
    fading = ((1.35 - slope) / 0.6).clip(0.0, 1.0).fillna(0.5)

    # Wild stocks get less, so no single name dominates account risk.
    stock_vol = close.pct_change().rolling(63, min_periods=20).std()
    stock_scale = (0.018 / stock_vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.5)

    target = ((0.2 + 0.75 * fading) * stock_scale).clip(0.0, 1.0)
    target = target.ewm(span=5, min_periods=1).mean()

    # No-trade band: only move when the target has drifted far enough.
    values = target.to_numpy()
    held = np.zeros(len(values))
    current = 0.0
    for i, want in enumerate(values):
        if np.isfinite(want) and abs(want - current) >= 0.12:
            current = float(want)
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
