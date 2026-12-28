import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    mkt_ret = mkt.pct_change()
    ret = close.pct_change()

    # Market volatility: recent level and its slope against the longer run.
    mkt_fast = mkt_ret.ewm(span=15, min_periods=15).std() * np.sqrt(252)
    mkt_slow = mkt_ret.rolling(126, min_periods=60).std() * np.sqrt(252)

    # The stock's own volatility against its own history.
    own_fast = ret.ewm(span=20, min_periods=20).std()
    own_slow = ret.rolling(252, min_periods=60).std()

    level = (0.14 / mkt_fast).clip(upper=1.0)
    slope = (mkt_slow / mkt_fast).clip(lower=0.5, upper=1.0)
    own = (own_slow / own_fast).clip(lower=0.4, upper=1.0)

    target = (level * slope * own).clip(0.0, 1.0)

    # Only trade when the target moves far enough from the position held.
    held = 0.0
    out = np.zeros(len(bars))
    for i, t in enumerate(target.to_numpy()):
        if np.isfinite(t):
            if abs(t - held) >= 0.2 or (t >= 0.95 and held < 1.0):
                held = 1.0 if t >= 0.95 else round(float(t) * 10) / 10
        out[i] = held

    return pd.Series(out, index=bars.index)
