import numpy as np
import pandas as pd

WINDOW = 60          # days for market beta and residual noise
DIP_DAYS = 5         # length of the dip
DIP_Z = 1.0          # dip size, in noise units
HOLD_DAYS = 20       # days held after a dip; also the volatility window
TARGET_VOL = 0.01    # daily volatility a full position is allowed to have


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()
    mret = bars["mkt_close"].pct_change()

    # Part of each day's move that the market does not explain
    beta = ret.rolling(WINDOW).cov(mret) / mret.rolling(WINDOW).var()
    resid = ret - beta.shift(1) * mret

    # Recent residual move against the noise level before it.
    # The tiny floor ignores rounding noise when the symbol is the market itself.
    noise = resid.rolling(WINDOW).std().shift(DIP_DAYS)
    noise = noise.where(noise > 1e-8)
    z = resid.rolling(DIP_DAYS).sum() / (noise * np.sqrt(DIP_DAYS))

    # Long if any dip fired in the last HOLD_DAYS days
    held = (z < -DIP_Z).astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    # Smaller positions in more volatile stocks, never above fully long
    vol = ret.rolling(HOLD_DAYS).std()
    size = (TARGET_VOL / vol).clip(upper=1.0)

    return (held * size).fillna(0.0).clip(0.0, 1.0)
