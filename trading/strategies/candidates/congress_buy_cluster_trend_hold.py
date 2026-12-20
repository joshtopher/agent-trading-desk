"""congress_buy_cluster_trend_hold: When new House purchase filings arrive for a stock in an uptrend (above 200d SMA) and buys outnumber sells, informed interest tends to precede drift.
Hold 30 trading days, exit early if close drops under the 100d SMA."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    idx = bars.index
    if "sig_congress_buys_30d" not in bars.columns or "sig_congress_sells_30d" not in bars.columns:
        return pd.Series(0.0, index=idx)
    buys = bars["sig_congress_buys_30d"].fillna(0.0)
    sells = bars["sig_congress_sells_30d"].fillna(0.0)
    sma200 = close.rolling(200).mean()
    sma100 = close.rolling(100).mean()

    new_buys = buys > buys.shift(5)
    event = (new_buys & (buys >= sells) & (buys >= 1) & (close > sma200)).fillna(False).values
    above100 = (close > sma100).fillna(False).values

    n = len(idx)
    pos = np.zeros(n)
    hold_left = 0
    for i in range(n):
        if hold_left > 0:
            if above100[i]:
                pos[i] = 1.0
                hold_left -= 1
            else:
                hold_left = 0
        if event[i] and above100[i]:
            hold_left = 30
            pos[i] = 1.0
    return pd.Series(pos, index=idx).clip(0.0, 1.0)
