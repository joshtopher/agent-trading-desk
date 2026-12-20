"""obv_accumulation_uptrend_hold: Rising on-balance volume above its 50d average shows net accumulation. Hold only while OBV is rising, close is above its 200d SMA and above its 50d SMA; step aside when volume flow turns to distribution."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    vol = bars["volume"].astype(float)
    direction = np.sign(close.diff()).fillna(0.0)
    obv = (direction * vol).cumsum()
    obv_avg = obv.rolling(50).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    accumulating = obv > obv_avg
    trend = (close > sma200) & (close > sma50)
    raw = (accumulating & trend).astype(float)

    # require 3 consecutive days of the condition to cut whipsaw
    sig = (raw.rolling(3).min() == 1.0).astype(float)
    # stay in until the condition is fully off for 2 days
    off = (raw.rolling(2).max() == 0.0)
    state = sig.where(sig == 1.0, np.nan)
    state[off] = 0.0
    state = state.ffill().fillna(0.0)
    return state.clip(0.0, 1.0)
