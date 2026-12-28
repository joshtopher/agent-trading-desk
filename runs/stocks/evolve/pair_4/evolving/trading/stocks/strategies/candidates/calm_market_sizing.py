import numpy as np
import pandas as pd

FAST = 20          # days of recent market volatility
SLOW = 252         # days that define "normal" volatility
CEILING = 0.15     # annualised volatility never treated as more normal than this
STEPS = 4          # position moves in quarters, which limits turnover


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    mkt_ret = bars["mkt_close"].pct_change()

    recent = mkt_ret.rolling(FAST, min_periods=FAST).std() * np.sqrt(252)
    normal = mkt_ret.rolling(SLOW, min_periods=FAST).std() * np.sqrt(252)

    # Full size when recent risk is no higher than normal, smaller in proportion above it.
    target = (normal.clip(upper=CEILING) / recent).clip(0.0, 1.0)
    target = (target * STEPS).round() / STEPS

    return target.fillna(0.0)
