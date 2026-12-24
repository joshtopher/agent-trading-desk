"""congress_buy_filing_dip_entry: In uptrends (close > 200d SMA), a new House purchase filing in the last 3 days while price sits below its 10d mean and congress sells are not higher than buys marks a dip with informed interest behind it.
Buy it; exit on close above the 5d SMA or after 8 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma200 = close.rolling(200).mean()
    sma10 = close.rolling(10).mean()
    sma5 = close.rolling(5).mean()

    if "sig_congress_buys_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].astype(float).fillna(0.0)
    else:
        buys = pd.Series(0.0, index=bars.index)
    if "sig_congress_sells_30d" in bars.columns:
        sells = bars["sig_congress_sells_30d"].astype(float).fillna(0.0)
    else:
        sells = pd.Series(0.0, index=bars.index)

    new_filing = (buys.diff() > 0).astype(float).rolling(3, min_periods=1).max() > 0
    supportive = buys >= sells

    entry = (
        new_filing
        & supportive
        & (buys > 0)
        & (close > sma200)
        & (close < sma10)
    ).fillna(False).values

    c = close.values
    s5 = sma5.values
    up = (close > sma200).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if (not np.isnan(s5[i]) and c[i] > s5[i]) or days >= 8 or not up[i]:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0

    return pd.Series(pos, index=bars.index)
