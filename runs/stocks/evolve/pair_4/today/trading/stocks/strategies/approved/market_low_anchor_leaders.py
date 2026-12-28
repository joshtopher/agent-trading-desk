import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    log_c = np.log(close.where(close > 0)).ffill()
    log_m = np.log(mkt.where(mkt > 0)).ffill()
    ret = log_c.diff()
    mret = log_m.diff()

    # Trailing beta and the noise left after removing the market
    var_m = mret.rolling(252, min_periods=63).var()
    beta = ret.rolling(252, min_periods=63).cov(mret) / var_m.replace(0, np.nan)
    beta = beta.clip(0.3, 2.5)
    resid = ret - beta * mret
    idio = resid.rolling(126, min_periods=63).std()

    c = log_c.to_numpy()
    m = log_m.to_numpy()
    b = beta.to_numpy()
    s = idio.to_numpy()
    n = len(bars)

    # Excess return since the market's lowest close of the past 126 days
    score = np.full(n, np.nan)
    window = 126
    for t in range(window - 1, n):
        start = t - window + 1
        seg = m[start:t + 1]
        if np.isnan(seg).any():
            continue
        # most recent occurrence of the low
        anchor = t - int(np.argmin(seg[::-1]))
        days = t - anchor
        if not (np.isfinite(b[t]) and np.isfinite(s[t]) and s[t] > 0):
            continue
        excess = (c[t] - c[anchor]) - b[t] * (m[t] - m[anchor])
        # the floor on days keeps a brand-new low from giving a loud reading
        z = excess / (s[t] * math.sqrt(max(days, 21)))
        if np.isfinite(z):
            score[t] = z

    z = pd.Series(score, index=bars.index).rolling(5, min_periods=1).mean()
    tilt = np.tanh(z).fillna(0.0)
    stock_part = 0.65 + 0.35 * tilt

    # Market risk throttle: turbulence and a broken long trend
    mvol = mret.rolling(21, min_periods=10).std() * math.sqrt(252)
    vol_scale = (0.15 / mvol.replace(0, np.nan)).clip(0.35, 1.0).fillna(1.0)
    long_avg = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(mkt < long_avg, 0.7, 1.0), index=bars.index)

    target = (stock_part * vol_scale * trend_scale).clip(0.0, 1.0).to_numpy()

    # Wide no-trade band to hold down costs
    out = np.zeros(n)
    pos = 0.0
    for t in range(n):
        x = target[t]
        if np.isfinite(x) and abs(x - pos) >= 0.15:
            pos = x
        out[t] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
