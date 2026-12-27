import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared premise of the recent rejections (selective price-timed entries pay
    # enough while mostly flat) is dropped: every name is held by default.
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Market state, with a hysteresis band around the 150-day average.
    avg = mkt.rolling(150, min_periods=60).mean()
    mvol = mret.rolling(20, min_periods=20).std() * np.sqrt(252)
    gap = (mkt / avg - 1.0).to_numpy()
    vol_now = mvol.to_numpy()

    weak = np.zeros(len(bars), dtype=bool)
    below = False
    stressed = False
    for i in range(len(bars)):
        if not np.isnan(gap[i]):
            if gap[i] < -0.02:
                below = True
            elif gap[i] > 0.01:
                below = False
        if not np.isnan(vol_now[i]):
            if vol_now[i] > 0.23:
                stressed = True
            elif vol_now[i] < 0.18:
                stressed = False
        weak[i] = below or stressed

    # Sensitivity to the market over the past six months.
    cov = ret.rolling(126, min_periods=60).cov(mret)
    var = mret.rolling(126, min_periods=60).var()
    beta = (cov / var.replace(0.0, np.nan)).to_numpy()

    # Risk-scaled base size, so volatile names get less capital.
    svol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    base = (0.22 / svol.replace(0.0, np.nan)).clip(0.2, 1.0).fillna(0.5).to_numpy()

    months = bars.index.month
    out = np.zeros(len(bars))
    held = 0.0
    bucket = 0.6
    size = 0.5
    prev_weak = False
    for i in range(len(bars)):
        new_month = i == 0 or months[i] != months[i - 1]
        # Beta group and size are refreshed monthly to limit churn.
        if new_month or np.isnan(beta[i - 1]):
            size = base[i]
            b = beta[i]
            if np.isnan(b):
                bucket = 0.6
            elif b < 0.8:
                bucket = 1.0
            elif b < 1.15:
                bucket = 0.5
            else:
                bucket = 0.0

        target = size * bucket if weak[i] else size

        # Trade on regime changes, exits, or material size differences only.
        if weak[i] != prev_weak or target == 0.0 or abs(target - held) >= 0.12:
            held = target
        prev_weak = weak[i]
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
