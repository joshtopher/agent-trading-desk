import math

import numpy as np
import pandas as pd

TREND_DAYS = 200
BAND = 0.03
VOL_DAYS = 60
VOL_TARGET = 0.25
MIN_STEP = 0.25


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)

    # One slow trend filter: in above the upper band, out below the lower band,
    # otherwise keep the previous state. Uses past and current rows only.
    ref = close.rolling(TREND_DAYS, min_periods=TREND_DAYS // 2).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[close > ref * (1.0 + BAND)] = 1.0
    state[close < ref * (1.0 - BAND)] = 0.0
    trend = state.ffill().fillna(0.0)

    # Size by the stock's own recent volatility
    vol = close.pct_change().rolling(VOL_DAYS, min_periods=VOL_DAYS // 2).std() * math.sqrt(252)
    size = (VOL_TARGET / vol.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.0)

    target = (trend * size).fillna(0.0).clip(0.0, 1.0).to_numpy()

    # Resize only on large changes (or a full exit) to limit costs
    pos = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target):
        if t <= 0.0:
            held = 0.0
        elif held == 0.0 or abs(t - held) >= MIN_STEP:
            held = float(t)
        pos[i] = held

    return pd.Series(pos, index=bars.index)
