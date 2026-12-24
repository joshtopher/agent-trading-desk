"""leader_eight_day_low_congress_veto: Long-term leaders (126d rank >= 0.5, above 200d SMA) closing at an 8-day low are resting, not broken; buy and exit above the 5d SMA or after 7 days.
Skip when House members' 30d sales of the stock are heavy (>=3 and above purchases)."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    low8 = close.rolling(8).min()
    rank = bars["xs_rank_126"]

    if "sig_congress_sells_30d" in bars.columns:
        sells = bars["sig_congress_sells_30d"].fillna(0.0)
    else:
        sells = pd.Series(0.0, index=bars.index)
    if "sig_congress_buys_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].fillna(0.0)
    else:
        buys = pd.Series(0.0, index=bars.index)
    heavy_sells = (sells >= 3) & (sells > buys)

    entry = (
        (close > sma200)
        & (close <= low8)
        & (rank >= 0.5)
        & (~heavy_sells)
    )

    entry_v = entry.fillna(False).values
    c = close.values
    s5 = sma5.values
    out = np.zeros(len(close))
    holding = False
    days = 0
    for i in range(len(close)):
        if holding:
            days += 1
            if (not np.isnan(s5[i]) and c[i] > s5[i]) or days >= 7:
                holding = False
                days = 0
        if not holding and entry_v[i]:
            holding = True
            days = 0
        out[i] = 1.0 if holding else 0.0
    return pd.Series(out, index=bars.index)
