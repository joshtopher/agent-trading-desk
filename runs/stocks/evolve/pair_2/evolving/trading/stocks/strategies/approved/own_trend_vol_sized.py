import math

import numpy as np
import pandas as pd

# A stock is held while its close is at or above its own average over this many days.
TREND_DAYS = 200

# Daily volatility each full-size position is scaled towards.
RISK_TARGET = 0.013
SIZE_STEP = 0.25


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)

    vol = close.pct_change().rolling(63, min_periods=42).std()
    raw = (RISK_TARGET / vol.replace(0.0, np.nan)).clip(upper=1.0).to_numpy()
    # False while the average is still warming up, so early bars are not excluded.
    below = (close < close.rolling(TREND_DAYS).mean()).to_numpy()

    out = np.zeros(len(bars))
    size = 0.0
    for i in range(len(bars)):
        if below[i]:
            size = 0.0
        elif not np.isnan(raw[i]):
            # Resize only on a material change, to keep turnover and costs low.
            if size == 0.0 or abs(raw[i] - size) >= SIZE_STEP:
                size = max(SIZE_STEP, math.floor(raw[i] / SIZE_STEP + 0.5) * SIZE_STEP)
                size = min(1.0, size)
        out[i] = size

    return pd.Series(out, index=bars.index)
