import numpy as np
import pandas as pd

TREND_DAYS = 200   # long average for both the market and the stock
SMOOTH_DAYS = 20   # smoothed stock price, to avoid flicker at the long average
LOW_DAYS = 5       # market washout: SPY closes at its lowest in this many days
HOLD_DAYS = 10     # how long the extra position stays on after a washout
CORE = 0.5         # position held in a healthy uptrend without a recent washout


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    mkt_up = mkt > mkt.rolling(TREND_DAYS).mean()
    stock_up = close.rolling(SMOOTH_DAYS).mean() > close.rolling(TREND_DAYS).mean()

    washout = (mkt <= mkt.rolling(LOW_DAYS).min()).astype(float)
    recent = washout.rolling(HOLD_DAYS, min_periods=1).max()

    position = (mkt_up & stock_up).astype(float) * (CORE + (1.0 - CORE) * recent)
    return pd.Series(np.asarray(position), index=bars.index).fillna(0.0).clip(0.0, 1.0)
