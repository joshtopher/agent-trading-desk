import numpy as np
import pandas as pd

TREND_DAYS = 200   # long-term uptrend
SHORT_DAYS = 5     # defines both the market dip and the stock's bounce
MAX_HOLD = 10      # give up if no bounce
VOL_DAYS = 20      # volatility estimate for sizing
VOL_TARGET = 0.02  # daily volatility at which a position is full size


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    uptrend = close > close.rolling(TREND_DAYS).mean()
    market_dip = mkt <= mkt.rolling(SHORT_DAYS).min()
    bounce = close > close.rolling(SHORT_DAYS).mean()

    # Smaller positions in volatile names, fixed at entry to avoid churn.
    vol = close.pct_change().rolling(VOL_DAYS).std()
    size = (VOL_TARGET / vol.replace(0, np.nan)).clip(upper=1.0).fillna(0.0)

    enter = (uptrend & market_dip).to_numpy()
    leave = bounce.to_numpy()
    size_v = size.to_numpy()

    pos = np.zeros(len(bars))
    current = 0.0
    held = 0
    for i in range(len(bars)):
        if current > 0.0:
            held += 1
            if leave[i] or held >= MAX_HOLD:
                current = 0.0
        elif enter[i]:
            current = size_v[i]
            held = 0
        pos[i] = current

    return pd.Series(pos, index=bars.index)
