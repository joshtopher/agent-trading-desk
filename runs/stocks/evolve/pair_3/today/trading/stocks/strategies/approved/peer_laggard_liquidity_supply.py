import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Slow peer-relative reversal tilt with risk scaling.

    Assumption dropped from earlier rejects: that a stock must sit flat until a
    specific price event or filter says to enter. Here every name is always held
    a little, and size leans toward names that lagged peers over the last month.
    Every input uses only bars up to and including day t.
    """
    close = bars["close"].astype(float)
    ret = close.pct_change()

    # Peer standing over the past month, smoothed over a week to limit churn.
    rank = bars["xs_rank_21"].astype(float).fillna(0.5)
    rank = rank.rolling(5, min_periods=1).mean()

    # 0.20 for the strongest recent names, 0.90 for the weakest.
    tilt = 0.20 + 0.70 * (1.0 - rank).clip(0.0, 1.0)

    # Laggards can be falling for real reasons: scale down wild names.
    stock_vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    stock_scale = (0.28 / stock_vol).clip(0.35, 1.0).fillna(0.7)

    # Liquidity supply is dangerous while the whole market is turbulent.
    mkt_ret = bars["mkt_close"].astype(float).pct_change()
    mkt_vol = mkt_ret.rolling(20, min_periods=10).std() * np.sqrt(252)
    mkt_scale = (0.15 / mkt_vol).clip(0.35, 1.0).fillna(0.8)

    target = (tilt * stock_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band: move only when the target has shifted materially.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.12:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
