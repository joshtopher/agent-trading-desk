"""atr_pullback_to_mean: In uptrends (close > 200d SMA, positive 100d return), a close more than 1.5 ATRs below the 20d mean is a stretched pullback that tends to revert to the mean.
Buy it; exit when close regains the 20d mean or after 8 days. Short holds and low exposure limit drawdown."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    sma200 = close.rolling(200).mean()
    mom100 = close / close.shift(100) - 1.0
    z = (close - sma20) / atr

    entry = (close > sma200) & (mom100 > 0) & (z < -1.5)
    exit_ = z >= 0

    n = len(close)
    out = [0.0] * n
    entry_v = entry.fillna(False).values
    exit_v = exit_.fillna(False).values
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_v[i] or days >= 8:
                holding = False
                days = 0
        elif entry_v[i]:
            holding = True
            days = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=bars.index, dtype=float)
