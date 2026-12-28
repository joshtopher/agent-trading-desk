import numpy as np
import pandas as pd

BETA_WINDOW = 60     # days for market beta and residual noise
DIP_DAYS = 5         # length of the residual dip
DIP_Z = 1.5          # dip size, in noise units
TREND_WINDOW = 200   # long-term uptrend average
HOLD_DAYS = 20       # days each position is held


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mret = bars["mkt_close"].pct_change()

    # Part of each day's move that the market does not explain
    beta = ret.rolling(BETA_WINDOW).cov(mret) / mret.rolling(BETA_WINDOW).var()
    resid = ret - beta.shift(1) * mret

    # Recent residual move, measured against the noise level before it
    noise = resid.rolling(BETA_WINDOW).std().shift(DIP_DAYS)
    z = resid.rolling(DIP_DAYS).sum() / (noise.replace(0.0, np.nan) * np.sqrt(DIP_DAYS))

    trend = close > close.rolling(TREND_WINDOW).mean()
    entry = ((z < -DIP_Z) & trend).to_numpy()

    out = np.zeros(len(bars))
    days_left = 0
    for i in range(len(bars)):
        if days_left > 0:
            days_left -= 1
        elif entry[i]:
            days_left = HOLD_DAYS
        out[i] = 1.0 if days_left > 0 else 0.0

    return pd.Series(out, index=bars.index)
