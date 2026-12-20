"""market_selloff_uptrend_rebound: When SPY, still above its 200d SMA, falls 2%+ over 3 days, the market-wide selloff is liquidity-driven and tends to rebound.
Hold the stock for 5 days after the trigger, then go flat; short exposure limits drawdown."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    m = bars["mkt_close"]
    sma200 = m.rolling(200).mean()
    ret3 = m / m.shift(3) - 1.0
    trigger = ((ret3 <= -0.02) & (m > sma200)).fillna(False).values

    n = len(bars)
    sig = np.zeros(n)
    hold = 0
    for i in range(n):
        if trigger[i]:
            hold = 5
        if hold > 0:
            sig[i] = 1.0
            hold -= 1
    return pd.Series(sig, index=bars.index)
