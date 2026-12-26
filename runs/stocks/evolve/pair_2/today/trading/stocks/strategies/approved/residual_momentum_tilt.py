"""Residual (beta-adjusted) momentum tilt.

Premise dropped from recent rejections: that a single price trait, held in a
sparse or static way, earns enough after costs. Here the book stays broadly
invested and position size varies continuously with the evidence.
"""
import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    r = close.pct_change()
    m = mkt.pct_change()

    # Market beta from the past year, then the part of each day it does not explain.
    var = m.rolling(252, min_periods=126).var()
    beta = r.rolling(252, min_periods=126).cov(m) / var.replace(0, np.nan)
    resid = r - beta.clip(0.0, 3.0) * m

    # About 11 months of residual return, skipping the latest month, as a t-statistic.
    past = resid.shift(21)
    total = past.rolling(231, min_periods=126).sum()
    count = past.rolling(231, min_periods=126).count()
    noise = past.rolling(231, min_periods=126).std() * np.sqrt(count)
    score = total / noise.where(noise > 1e-6)
    # Neutral weight when there is no history, or for the market itself.
    score = score.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    tilt = (0.5 + 0.45 * score).clip(0.0, 1.0)

    # Risk control: the stock's own volatility and the market's state.
    vol = r.rolling(63, min_periods=20).std() * math.sqrt(252)
    stock_scale = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    mvol = m.rolling(21, min_periods=10).std() * math.sqrt(252)
    calm = (0.15 / mvol).clip(0.35, 1.0).fillna(0.7)

    long_avg = mkt.rolling(200, min_periods=60).mean()
    gap = (mkt / long_avg - 1.0).fillna(0.0)
    trend = (0.65 + 12.0 * gap).clip(0.3, 1.0)

    target = (tilt * stock_scale * calm * trend).clip(0.0, 1.0).fillna(0.0)

    # Trade only on meaningful changes, to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, x in enumerate(values):
        if abs(x - held) >= 0.15 or (x < 0.05 and held > 0.0):
            held = 0.0 if x < 0.05 else float(x)
        out[i] = held

    return pd.Series(out, index=bars.index)
