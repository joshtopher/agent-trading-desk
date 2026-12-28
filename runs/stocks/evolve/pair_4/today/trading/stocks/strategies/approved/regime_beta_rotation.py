import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    stock_ret = close.pct_change()
    mkt_ret = mkt.pct_change()

    # Market health from SPY only: long trend, medium trend, and calm.
    above_trend = (mkt > mkt.rolling(200, min_periods=100).mean()).astype(float)
    rising = (mkt > mkt.shift(63)).astype(float)
    vol = mkt_ret.rolling(21, min_periods=21).std()
    usual_vol = vol.rolling(252, min_periods=105).median()
    calm = (vol < 1.25 * usual_vol).astype(float)
    health = ((above_trend + rising + calm) / 3.0).rolling(5, min_periods=1).mean()

    # Sensitivity to the market over about six months.
    cov = stock_ret.rolling(126, min_periods=63).cov(mkt_ret)
    var = mkt_ret.rolling(126, min_periods=63).var()
    beta = cov / var.replace(0.0, np.nan)
    defensive = ((1.35 - beta) / 0.75).clip(0.0, 1.0)

    # Healthy market: hold everything, slightly less of the most sensitive names.
    # Weak market: hold mainly the low-beta names, at a smaller size.
    healthy_size = 0.7 + 0.2 * defensive
    weak_size = 0.6 * defensive
    target = health * healthy_size + (1.0 - health) * weak_size
    target = target.where(beta.notna(), 0.0).fillna(0.0).clip(0.0, 1.0)

    # Trade only on material changes, to keep costs low.
    held = 0.0
    out = np.zeros(len(target))
    for i, want in enumerate(target.to_numpy()):
        if abs(want - held) >= 0.15 or (want < 0.05 and held > 0.0):
            held = 0.0 if want < 0.05 else float(want)
        out[i] = held

    return pd.Series(out, index=bars.index)
