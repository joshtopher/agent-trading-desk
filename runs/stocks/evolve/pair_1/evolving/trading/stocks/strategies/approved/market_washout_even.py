import numpy as np
import pandas as pd

RISK = 0.25   # target annualised volatility per stock
LONG = 126    # window for the market's recent high
MEMORY = 40   # volatility window, and how long a washout is remembered
DIP = 0.05    # market fall from its high that counts as a washout
TREND = 20    # market trend average, and the days used to confirm the turn


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Stock volatility (annualised); size falls as risk rises
    vol = close.pct_change().rolling(MEMORY, min_periods=MEMORY // 2).std() * np.sqrt(252)
    size = (RISK / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Market washout: SPY was recently well under its high
    mkt_dd = mkt / mkt.rolling(LONG, min_periods=MEMORY).max() - 1.0
    washed = (mkt_dd.rolling(MEMORY, min_periods=1).min() <= -DIP).astype(float)

    # Turn: share of recent days SPY closed above its trend average
    above = (mkt > mkt.rolling(TREND).mean()).astype(float)
    turn = above.rolling(TREND, min_periods=1).mean()

    # Half-sized core, rising to full size as the market recovers from a washout
    target = size * (1.0 + washed * turn) / 2.0

    # Coarse steps keep turnover and costs low
    target = (target * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
