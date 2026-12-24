"""market_ten_day_low_rebound: When SPY, above its 200d SMA, closes at a 10-day low, the market pullback inside a bull trend tends to bounce. Buy stocks also above their 200d SMA; exit when SPY closes above its 5d SMA or after 7 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    m = bars["mkt_close"]
    m_sma200 = m.rolling(200).mean()
    m_sma5 = m.rolling(5).mean()
    s_sma200 = close.rolling(200).mean()
    m_low10 = m.rolling(10).min()

    entry = ((m <= m_low10) & (m > m_sma200) & (close > s_sma200)).fillna(False).values
    exit_ = (m > m_sma5).fillna(False).values
    uptrend = ((m > m_sma200) & (close > s_sma200)).fillna(False).values

    n = len(bars)
    pos = np.zeros(n)
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_[i] or days >= 7 or not uptrend[i]:
                holding = False
        if not holding and entry[i]:
            holding = True
            days = 0
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=bars.index)
