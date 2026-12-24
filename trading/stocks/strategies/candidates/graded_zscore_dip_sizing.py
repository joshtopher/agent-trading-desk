"""graded_zscore_dip_sizing: In uptrends (close > 200d SMA), the deeper the close sits below its 10d mean in std units, the stronger the snapback. Scale exposure with dip depth (z<-1 starts, size up to 1.0 at z=-2.5), exit when z>0 or after 8 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma200 = close.rolling(200).mean()
    m = close.rolling(10).mean()
    s = close.rolling(10).std()
    z = (close - m) / s.replace(0, np.nan)
    up = (close > sma200).values
    zv = z.values
    n = len(close)
    out = np.zeros(n)
    held = 0
    active = False
    for i in range(n):
        if np.isnan(zv[i]) or not up[i]:
            active = False
            held = 0
            continue
        if active:
            held += 1
            if zv[i] > 0 or held >= 8:
                active = False
                held = 0
        if not active and zv[i] < -1.0:
            active = True
            held = 0
        if active:
            out[i] = float(np.clip((-zv[i] - 0.5) / 2.0, 0.3, 1.0))
    return pd.Series(out, index=bars.index)
