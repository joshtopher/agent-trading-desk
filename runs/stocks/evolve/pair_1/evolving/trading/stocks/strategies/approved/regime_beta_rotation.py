import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Market regime: three slow, independent health checks on SPY, averaged
    ma_long = mkt.rolling(200, min_periods=100).mean()
    ma_mid = mkt.rolling(50, min_periods=50).mean()
    mvol = mret.rolling(21, min_periods=21).std()
    mvol_typical = mvol.rolling(252, min_periods=100).median()

    above = (mkt > ma_long).astype(float).where(ma_long.notna(), 0.5)
    rising = (ma_mid > ma_mid.shift(20)).astype(float).where(ma_mid.shift(20).notna(), 0.5)
    calm = (mvol < 1.25 * mvol_typical).astype(float).where(mvol_typical.notna(), 0.5)
    health = ((above + rising + calm) / 3.0).rolling(10, min_periods=1).mean()

    # Stock's market sensitivity, shrunk toward 1 to reduce estimation noise
    cov = ret.rolling(252, min_periods=100).cov(mret)
    var = mret.rolling(252, min_periods=100).var()
    beta = (cov / var.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    beta = (0.8 * beta + 0.2).fillna(1.0)
    tilt = beta - 1.0

    strong = (0.70 + 0.60 * tilt).clip(0.30, 1.0)
    weak = (0.30 - 0.50 * tilt).clip(0.0, 0.60)
    base = health * strong + (1.0 - health) * weak

    # Size down volatile names
    vol = ret.rolling(63, min_periods=21).std()
    size = (0.018 / vol.replace(0.0, np.nan)).clip(0.25, 1.0)

    target = (base * size).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit churn
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, t in enumerate(values):
        if abs(t - held) >= 0.10 or (t == 0.0 and held > 0.0):
            held = float(t)
        out[i] = held

    return pd.Series(out, index=bars.index)
