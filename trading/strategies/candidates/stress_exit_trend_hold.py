"""stress_exit_trend_hold: Stay fully long in uptrends (close > 200d SMA) to keep buy-and-hold's drift, but step aside when stress appears: close under 50d SMA with 10d vol above 1.5x 60d vol.
Re-enter once close recovers above its 20d SMA and the 200d trend holds; this cuts crash drawdowns at low turnover."""

import numpy as np
import pandas as pd


def generate_signals(bars: pandas.DataFrame) -> pandas.Series:
    close = bars["close"].astype(float)
    ret = close.pct_change()
    sma200 = close.rolling(200).mean()
    sma50 = close.rolling(50).mean()
    sma20 = close.rolling(20).mean()
    vol10 = ret.rolling(10).std()
    vol60 = ret.rolling(60).std()

    stress = (close < sma50) & (vol10 > 1.5 * vol60)
    broken = close < sma200
    reenter = (close > sma20) & (close > sma200)

    c = close.values
    s_stress = stress.values
    s_broken = broken.values
    s_re = reenter.values
    valid = (~np.isnan(sma200.values)) & (~np.isnan(vol60.values))

    pos = np.zeros(len(close))
    state = 0.0
    for i in range(len(close)):
        if not valid[i]:
            pos[i] = 0.0
            continue
        if state == 1.0:
            if s_stress[i] or s_broken[i]:
                state = 0.0
        else:
            if s_re[i] and not s_stress[i]:
                state = 1.0
        pos[i] = state
    return pd.Series(pos, index=bars.index).clip(0.0, 1.0)
