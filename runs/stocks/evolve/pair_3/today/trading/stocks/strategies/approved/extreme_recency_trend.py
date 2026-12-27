import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    window = 126

    # 1.0 means the extreme is today, 0.0 means it is at the far end of the window.
    # Only trailing windows are used.
    high_recency = close.rolling(window).apply(np.argmax, raw=True) / (window - 1)
    low_recency = close.rolling(window).apply(np.argmin, raw=True) / (window - 1)

    # Positive when the high is fresher than the low (uptrend), negative otherwise.
    gap = (high_recency - low_recency).rolling(10, min_periods=1).mean()
    gap = gap.fillna(0.0)

    # Lighter in volatile names.
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std() * math.sqrt(252)
    stock_scale = (0.28 / vol).clip(lower=0.35, upper=1.0).fillna(0.5)

    # Lighter when the whole market is turbulent, to limit account drawdown.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=10).std() * math.sqrt(252)
    mkt_scale = (0.17 / mkt_vol).clip(lower=0.45, upper=1.0).fillna(0.7)

    target = ((0.55 + 0.40 * gap) * stock_scale * mkt_scale).clip(0.0, 1.0)
    target = target.fillna(0.0)

    # No-trade band: move only when the target has shifted enough to pay for costs.
    held = 0.0
    out = np.zeros(len(target))
    for i, value in enumerate(target.to_numpy()):
        if abs(value - held) >= 0.08:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index)
