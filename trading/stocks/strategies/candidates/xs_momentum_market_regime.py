"""xs_momentum_market_regime: Stocks ranking in the top half of 6-month returns against peers tend to keep outperforming, but only while SPY is above its 200d SMA.
Enter at rank>=0.6, exit below 0.4 or when the market regime breaks; hysteresis keeps turnover low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    rank = bars["xs_rank_126"]
    rank_s = bars["xs_rank_63"]

    mkt_ok = (mkt > mkt.rolling(200).mean()) & (mkt > mkt.rolling(50).mean() * 0.97)
    stock_ok = close > close.rolling(100).mean()

    n = len(bars)
    out = np.zeros(n)
    pos = 0.0
    r = rank.values
    rs = rank_s.values
    m = mkt_ok.values
    s = stock_ok.values
    for i in range(n):
        if np.isnan(r[i]) or np.isnan(rs[i]) or not m[i]:
            pos = 0.0
        elif pos == 0.0:
            if r[i] >= 0.6 and rs[i] >= 0.4 and s[i]:
                pos = 1.0
        else:
            if r[i] < 0.4 or not s[i]:
                pos = 0.0
        out[i] = pos
    return pd.Series(out, index=bars.index)
