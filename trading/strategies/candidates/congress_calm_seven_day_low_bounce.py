"""congress_calm_seven_day_low_bounce: In uptrends (close > 200d SMA), a 7-day-low close is a pullback that tends to bounce, unless House members' 30d sales of the stock exceed purchases (insider-ish caution).
Exit on close above 5d SMA or after 7 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    low7 = close.rolling(7).min()

    if "sig_congress_sells_30d" in bars.columns:
        sells = bars["sig_congress_sells_30d"].fillna(0.0)
    else:
        sells = pd.Series(0.0, index=bars.index)
    if "sig_congress_buys_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].fillna(0.0)
    else:
        buys = pd.Series(0.0, index=bars.index)

    calm = sells <= buys + 1
    entry = (close > sma200) & (close <= low7) & calm

    entry_v = entry.fillna(False).values
    exit_v = (close > sma5).fillna(False).values
    trend_v = (close > sma200).fillna(False).values

    n = len(bars)
    out = np.zeros(n)
    held = 0
    for i in range(n):
        if held > 0:
            held += 1
            if exit_v[i] or held > 7 or not trend_v[i]:
                held = 0
        if held == 0 and entry_v[i]:
            held = 1
        out[i] = 1.0 if held > 0 else 0.0
    return pd.Series(out, index=bars.index)
