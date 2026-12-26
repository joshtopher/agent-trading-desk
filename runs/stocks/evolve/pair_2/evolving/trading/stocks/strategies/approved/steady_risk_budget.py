import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()

    # Size to a fixed risk budget using the higher of a fast and a slow volatility view.
    vol_short = ret.rolling(20, min_periods=20).std()
    vol_long = ret.rolling(120, min_periods=80).std()
    ann = np.maximum(vol_short, vol_long) * np.sqrt(252)
    size = (0.15 / ann).clip(upper=1.0)

    size_v = size.to_numpy()
    out = np.zeros(len(bars))
    pos = 0.0
    for i in range(len(bars)):
        s = size_v[i]
        if not np.isfinite(s):
            pos = 0.0
        elif pos == 0.0 or abs(s - pos) > 0.10:
            # Resize only when the risk estimate has moved enough to be worth the cost.
            pos = float(s)
        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
