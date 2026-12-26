import numpy as np
import pandas as pd

# Window for each stock's daily volatility, and the level a full position is scaled towards.
VOL_DAYS = 63
RISK_TARGET = 0.007

# Position sizes move in quarters, which keeps turnover and costs low.
SIZE_STEP = 0.25


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)

    vol = close.pct_change().rolling(VOL_DAYS).std()
    raw = (RISK_TARGET / vol.replace(0.0, np.nan)).clip(upper=1.0).to_numpy()

    out = np.zeros(len(bars))
    size = 0.0
    for i in range(len(bars)):
        if not np.isnan(raw[i]):
            # Resize only when the target has moved by a full step.
            if size == 0.0 or abs(raw[i] - size) >= SIZE_STEP:
                size = max(SIZE_STEP, np.round(raw[i] / SIZE_STEP) * SIZE_STEP)
        out[i] = size

    return pd.Series(out, index=bars.index)
