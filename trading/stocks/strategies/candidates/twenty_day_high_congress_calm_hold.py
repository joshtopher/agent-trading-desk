"""twenty_day_high_congress_calm_hold: In uptrends (close > 200d SMA), a close at a 20-day high with a positive 5d return is a breakout that tends to drift for several days. Skip it when House members' 30d sales of the stock exceed their purchases; hold 5 days and exit early if close falls below the 10d mean."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma10 = close.rolling(10).mean()
    high20 = close.rolling(20).max()

    if "sig_congress_sells_30d" in bars.columns:
        sells = bars["sig_congress_sells_30d"].fillna(0.0)
    else:
        sells = pd.Series(0.0, index=bars.index)
    if "sig_congress_buys_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].fillna(0.0)
    else:
        buys = pd.Series(0.0, index=bars.index)

    congress_ok = sells <= buys
    entry = (
        (close > sma200)
        & (close >= high20)
        & (close.pct_change(5) > 0)
        & congress_ok
    )
    entry = entry.fillna(False).values
    below_mean = (close < sma10).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    held = 0
    for i in range(n):
        if held > 0:
            held += 1
            if held > 5 or below_mean[i]:
                held = 0
            else:
                pos[i] = 1.0
                continue
        if held == 0 and entry[i]:
            held = 1
            pos[i] = 1.0
    return pd.Series(pos, index=bars.index)
