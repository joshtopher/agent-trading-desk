import numpy as np
import pandas as pd

TREND = 150         # days in the trend average, for market and stock
BAND = 0.02         # buffer around the average to limit whipsaws
VOL_WINDOW = 63     # days used to measure volatility
VOL_TARGET = 0.25   # annualised volatility that earns a full position
RESIZE_STEP = 0.2   # smallest size change worth trading


def _uptrend(price: pd.Series) -> pd.Series:
    """On above the average plus the band, off below it minus the band, else unchanged."""
    ratio = price / price.rolling(TREND).mean()
    state = pd.Series(np.nan, index=price.index)
    state[ratio > 1 + BAND] = 1.0
    state[ratio < 1 - BAND] = 0.0
    return state.ffill().fillna(0.0)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    hold = (_uptrend(bars["mkt_close"]) > 0) & (_uptrend(close) > 0)

    # Volatility-based position size: calmer names get more capital
    vol = close.pct_change().rolling(VOL_WINDOW).std() * np.sqrt(252)
    raw_size = (VOL_TARGET / vol).clip(upper=1.0)

    out = np.zeros(len(bars))
    size = 0.0

    for i in range(len(bars)):
        s = raw_size.iloc[i]
        if not hold.iloc[i] or np.isnan(s):
            size = 0.0
        elif size == 0.0 or abs(s - size) > RESIZE_STEP:
            size = s
        out[i] = size

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
