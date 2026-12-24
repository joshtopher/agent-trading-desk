"""ibs_close_low_uptrend_bounce: In uptrends (close > 200d SMA), a close in the bottom 20% of the day's range (low IBS) reflects intraday selling exhaustion that tends to bounce.
Buy it; exit when IBS recovers above 0.7, after 5 days, or if the trend filter breaks."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    rng = (high - low).where((high - low) > 0)
    ibs = ((close - low) / rng).fillna(0.5)
    sma200 = close.rolling(200).mean()
    uptrend = (close > sma200).fillna(False)

    entry = ((ibs < 0.2) & uptrend).values
    exit_ = (ibs > 0.7).values
    up = uptrend.values

    out = []
    pos = 0.0
    held = 0
    for i in range(len(close)):
        if pos > 0:
            held += 1
            if exit_[i] or held >= 5 or not up[i]:
                pos = 0.0
                held = 0
        if pos == 0 and entry[i]:
            pos = 1.0
            held = 0
        out.append(pos)
    return pd.Series(out, index=bars.index, dtype=float)
