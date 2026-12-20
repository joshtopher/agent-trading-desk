"""nr7_uptrend_squeeze_hold: In uptrends (close > 200d SMA), a narrowest-range day in 7 (NR7) marks volatility compression that tends to resolve upward.
Buy the NR7 close, hold 3 days, exit early if close falls below the 20d SMA."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    rng = bars["high"] - bars["low"]
    sma200 = close.rolling(200).mean()
    sma20 = close.rolling(20).mean()
    nr7 = rng <= rng.rolling(7).min()
    entry = (nr7 & (close > sma200) & (close > sma20)).fillna(False).values
    ok = (close > sma20).fillna(False).values
    n = len(close)
    pos = [0.0] * n
    hold = 0
    for i in range(n):
        if hold > 0:
            if ok[i]:
                pos[i] = 1.0
                hold -= 1
            else:
                hold = 0
        if hold == 0 and pos[i] == 0.0 and entry[i]:
            pos[i] = 1.0
            hold = 3
    return pd.Series(pos, index=bars.index, dtype=float)
