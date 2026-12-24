"""leader_rsi14_oversold_hold: Stocks in the top half of 6-month returns (xs_rank_126 >= 0.5) above their 200d SMA that fall to RSI14 < 35 are leaders on a normal pullback.
Buy them and exit when RSI14 > 55 or after 10 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    sma200 = close.rolling(200).mean()
    rank = bars["xs_rank_126"]
    leader = (rank >= 0.5) | (rank.isna() & False)
    entry = ((rsi < 35) & (close > sma200) & leader).fillna(False).values
    exit_ = (rsi > 55).fillna(False).values

    n = len(close)
    out = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_[i] or days >= 10:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=bars.index)
