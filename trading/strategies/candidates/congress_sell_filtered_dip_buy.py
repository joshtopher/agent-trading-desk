"""congress_sell_filtered_dip_buy: In uptrends (close > 200d SMA), a close 2%+ below the 20d mean is a dip that tends to bounce, unless House members' 30d sales exceed their purchases (informed distribution).
Buy the dip when congress net selling is absent; exit above the 5d SMA or after 8 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma20 = close.rolling(20).mean()
    sma5 = close.rolling(5).mean()

    if "sig_congress_buys_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].fillna(0.0)
    else:
        buys = pd.Series(0.0, index=bars.index)
    if "sig_congress_sells_30d" in bars.columns:
        sells = bars["sig_congress_sells_30d"].fillna(0.0)
    else:
        sells = pd.Series(0.0, index=bars.index)

    heavy_selling = sells > buys
    uptrend = close > sma200
    dip = close < sma20 * 0.98
    entry = (uptrend & dip & ~heavy_selling).fillna(False).values
    bounce = (close > sma5).fillna(False).values
    broke = (~uptrend.fillna(False)).values

    pos = np.zeros(len(close))
    holding = False
    days = 0
    for i in range(len(close)):
        if holding:
            days += 1
            if bounce[i] or days >= 8 or broke[i]:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=close.index)
