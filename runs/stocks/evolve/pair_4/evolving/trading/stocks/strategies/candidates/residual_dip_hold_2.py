import numpy as np
import pandas as pd

BASE = 60      # days used to estimate beta and normal noise
DIP = 5        # days over which the dip is measured
DEPTH = 1.5    # dip size in units of normal noise
TREND = 200    # long-term average defining an uptrend
HOLD = 20      # days held after the latest dip signal


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mret = bars["mkt_close"].pct_change()

    # Part of each day's move that the market does not explain
    beta = ret.rolling(BASE).cov(mret) / mret.rolling(BASE).var()
    resid = ret - beta.shift(1) * mret

    # Recent residual move against the noise level before the dip began
    noise = resid.rolling(BASE).std().shift(DIP)
    z = resid.rolling(DIP).sum() / (noise.replace(0.0, np.nan) * np.sqrt(DIP))

    uptrend = close > close.rolling(TREND, min_periods=TREND // 2).mean()
    entry = (z < -DEPTH) & uptrend

    # Stay long for HOLD days; a fresh signal restarts the clock
    position = entry.astype(float).rolling(HOLD, min_periods=1).max()
    return position.fillna(0.0)
