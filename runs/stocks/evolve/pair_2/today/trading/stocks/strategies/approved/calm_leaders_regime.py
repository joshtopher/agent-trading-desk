import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Blend of 6-month and 3-month peer rank, lightly smoothed to limit churn
    rank = (0.6 * bars["xs_rank_126"] + 0.4 * bars["xs_rank_63"]).rolling(5).mean()

    # Market regime with a buffer band around the 150-day average
    mkt_ratio = mkt / mkt.rolling(150).mean()
    stock_avg = close.rolling(100).mean()

    # Volatility-based position size: calmer names get more capital
    vol = close.pct_change().rolling(63).std() * np.sqrt(252)
    raw_size = (0.25 / vol).clip(upper=1.0)

    out = np.zeros(len(bars))
    market_on = False
    holding = False
    size = 0.0

    for i in range(len(bars)):
        m = mkt_ratio.iloc[i]
        r = rank.iloc[i]
        a = stock_avg.iloc[i]
        s = raw_size.iloc[i]
        c = close.iloc[i]

        if not np.isnan(m):
            if m > 1.01:
                market_on = True
            elif m < 0.98:
                market_on = False

        if np.isnan(r) or np.isnan(a) or np.isnan(s):
            holding = False
        elif holding:
            if not market_on or r < 0.45 or c < 0.95 * a:
                holding = False
            elif abs(s - size) > 0.2:
                size = s
        elif market_on and r > 0.70 and c > a:
            holding = True
            size = s

        out[i] = size if holding else 0.0

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
