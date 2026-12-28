import numpy as np
import pandas as pd

WINDOW = 60          # days for market beta and residual noise
DIP_DAYS = 5         # length of the dip
DIP_Z = 1.0          # dip size, in noise units
TREND_WINDOW = 200   # long-term uptrend average
HOLD_DAYS = 20       # days held after the latest dip signal


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mret = bars["mkt_close"].pct_change()

    # Part of each day's move that the market does not explain
    beta = ret.rolling(WINDOW).cov(mret) / mret.rolling(WINDOW).var()
    resid = ret - beta.shift(1) * mret

    # Recent residual move against the noise level before it.
    # The tiny floor ignores rounding noise when the symbol is the market itself.
    noise = resid.rolling(WINDOW).std().shift(DIP_DAYS)
    noise = noise.where(noise > 1e-8)
    z = resid.rolling(DIP_DAYS).sum() / (noise * np.sqrt(DIP_DAYS))

    uptrend = close > close.rolling(TREND_WINDOW).mean()
    entry = ((z < -DIP_Z) & uptrend).astype(float)

    # Long if any entry signal fired in the last HOLD_DAYS days
    return entry.rolling(HOLD_DAYS, min_periods=1).max()
