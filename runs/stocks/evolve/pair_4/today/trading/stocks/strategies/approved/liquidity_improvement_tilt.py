import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    volume = bars["volume"].astype(float)

    # Price impact per dollar traded (Amihud). Outlier days are capped using
    # only the past year's distribution.
    ret = close.pct_change()
    dollars = (close * volume).where(volume > 0)
    impact = ret.abs() / dollars
    cap = impact.rolling(252, min_periods=63).quantile(0.95)
    impact = pd.Series(np.fmin(impact, cap), index=bars.index).where(impact.notna())

    recent = impact.rolling(42, min_periods=30).mean()
    normal = impact.rolling(252, min_periods=126).mean()
    # Positive when the stock has become easier to trade than usual.
    improvement = -np.log((recent / normal).where((recent > 0) & (normal > 0)))
    tilt = (0.72 + 0.7 * improvement).clip(0.25, 1.0).fillna(0.65)

    # Market risk throttle: smaller when SPY is more volatile than usual.
    mkt = bars["mkt_close"].astype(float)
    mret = mkt.pct_change()
    fast_vol = mret.rolling(21, min_periods=15).std()
    usual_vol = mret.rolling(504, min_periods=126).median()
    usual_vol = mret.rolling(21, min_periods=15).std().rolling(504, min_periods=126).median()
    throttle = (usual_vol / fast_vol).clip(0.35, 1.0).fillna(0.8)

    trend = mkt.rolling(200, min_periods=100).mean()
    weak = (mkt < trend).astype(float)
    throttle = throttle * (1.0 - 0.2 * weak)

    raw = (tilt * throttle).clip(0.0, 1.0).fillna(0.0).to_numpy()

    # Move in coarse steps with a dead band to keep turnover low.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw):
        if abs(target - held) >= 0.18:
            held = math.floor(target * 5.0 + 0.5) / 5.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
