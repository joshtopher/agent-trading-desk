"""Market volatility term structure.

Dropped assumption: the last ideas assumed that a stock-specific trait picks
winners well enough that holding only that subset pays. This one makes no
stock selection. The only timing input is the shape of SPY's volatility:
recent volatility compared with its own longer-run level.
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    mkt_ret = mkt.pct_change()
    short_vol = mkt_ret.rolling(15, min_periods=15).std()
    long_vol = mkt_ret.rolling(126, min_periods=63).std()
    ratio = short_vol / long_vol.replace(0.0, np.nan)

    # 1.0 when short-run vol is at or below 0.9x long-run, 0.0 at 1.5x or above
    calm = ((1.5 - ratio) / 0.6).clip(0.0, 1.0)
    calm = calm.rolling(5, min_periods=1).mean()

    # A slow bear market can have a flat volatility curve, so carry less then
    slow_mean = mkt.rolling(200, min_periods=100).mean()
    backdrop = pd.Series(np.where(mkt < slow_mean, 0.4, 1.0), index=bars.index)

    # Mild, slow risk sizing so that very wild names do not dominate the account
    stock_vol = close.pct_change().rolling(126, min_periods=42).std() * np.sqrt(252)
    size = (0.30 / stock_vol.replace(0.0, np.nan)).clip(0.35, 1.0)

    target = (calm * backdrop * size).fillna(0.0).to_numpy()

    # Trade only when the target has moved enough, which keeps costs low
    position = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target):
        if abs(want - held) >= 0.2 or (want < 0.05 and held > 0.0):
            held = 0.0 if want < 0.05 else float(want)
        position[i] = held

    return pd.Series(position, index=bars.index).clip(0.0, 1.0)
