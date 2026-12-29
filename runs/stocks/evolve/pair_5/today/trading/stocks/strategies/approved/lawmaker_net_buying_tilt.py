"""Lawmaker net-buying tilt.

Dropped premise: that a rising risk or stress gauge tells us when to get out.
Here there is no market timing. The position comes from who has been buying
(House disclosures, by filing date), scaled by a slow one-year risk budget so
that wild stocks take less capital.
"""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    index = bars.index

    empty = pd.Series(np.nan, index=index)
    buys = bars.get("sig_congress_buys_30d", empty).astype(float).fillna(0.0)
    sells = bars.get("sig_congress_sells_30d", empty).astype(float).fillna(0.0)

    # Average the 30-day counts over a quarter so that one filing fades slowly.
    b = buys.rolling(63, min_periods=1).mean()
    s = sells.rolling(63, min_periods=1).mean()

    # Net balance in (-1, 1). The added 1.0 shrinks thinly traded names to zero.
    balance = (b - s) / (b + s + 1.0)

    # Neutral holding of 0.55; net buying raises it, net selling lowers it.
    tilt = (0.55 + 1.5 * balance).clip(0.1, 1.0)

    # Slow risk budget: one-year volatility, so it sizes names rather than times them.
    returns = close.pct_change()
    vol = returns.rolling(252, min_periods=60).std() * np.sqrt(252)
    budget = (0.20 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    target = (tilt * budget).fillna(0.0)

    # Coarse steps keep turnover and costs low.
    position = (target * 10.0).round() / 10.0
    return position.clip(0.0, 1.0)
