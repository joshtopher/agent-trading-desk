"""congress_buy_laggard_rebound: In uptrends (close > 200d SMA), a stock in the bottom quartile of 21d returns vs peers, below its 10d mean, while House members were net buyers (30d buys > sells) is a laggard with informed support.
Buy; exit on close above 5d SMA or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma10 = close.rolling(10).mean()
    sma5 = close.rolling(5).mean()

    buys = bars["sig_congress_buys_30d"].fillna(0) if "sig_congress_buys_30d" in bars else pd.Series(0.0, index=bars.index)
    sells = bars["sig_congress_sells_30d"].fillna(0) if "sig_congress_sells_30d" in bars else pd.Series(0.0, index=bars.index)

    weak = bars["xs_rank_21"] <= 0.25
    entry = ((close > sma200) & weak & (close < sma10) & (buys >= 1) & (buys > sells)).fillna(False).values
    exit_ = (close > sma5).fillna(False).values

    n = len(bars)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_[i] or days >= 6:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
