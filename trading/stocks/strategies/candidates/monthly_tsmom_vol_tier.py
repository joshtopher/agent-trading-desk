"""monthly_tsmom_vol_tier: A stock's own 6-month return tends to persist, so hold when it is positive, decided only once a month to keep trades few.
Size is full in calm vol and half in high vol, which limits drawdown."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mom = close / close.shift(126) - 1.0
    vol = ret.rolling(60).std() * np.sqrt(252)
    vol_med = vol.rolling(252, min_periods=60).median()

    raw = pd.Series(0.0, index=bars.index)
    on = mom > 0
    calm = vol <= vol_med * 1.2
    raw[on & calm] = 1.0
    raw[on & ~calm] = 0.5
    raw[mom.isna() | vol.isna() | vol_med.isna()] = 0.0

    # decide only every 21 bars, hold in between (few trades)
    n = len(bars)
    out = np.zeros(n)
    cur = 0.0
    vals = raw.values
    for i in range(n):
        if i % 21 == 0:
            cur = vals[i]
        out[i] = cur
    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
