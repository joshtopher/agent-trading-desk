"""shock_exit_trend_hold: Stay long in uptrends (close > 200d SMA) to keep the equity drift, but step aside after a shock: 5d return below -1.5 sigma (60d vol scaled) while under the 20d SMA.
Re-enter once close recovers above the 20d SMA, which avoids crash drawdowns."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ret = close.pct_change()
    sma200 = close.rolling(200).mean()
    sma20 = close.rolling(20).mean()
    vol60 = ret.rolling(60).std()
    ret5 = close.pct_change(5)
    z5 = ret5 / (vol60 * np.sqrt(5))

    shock = ((z5 < -1.5) & (close < sma20)).fillna(False).values
    up = (close > sma200).fillna(False).values
    rec = (close > sma20).fillna(False).values

    n = len(close)
    out = np.zeros(n)
    in_pos = False
    sidelined = False
    for i in range(n):
        if not up[i]:
            in_pos = False
            sidelined = False
        else:
            if shock[i]:
                sidelined = True
            elif sidelined and rec[i]:
                sidelined = False
            in_pos = not sidelined
        out[i] = 1.0 if in_pos else 0.0
    return pd.Series(out, index=bars.index)
