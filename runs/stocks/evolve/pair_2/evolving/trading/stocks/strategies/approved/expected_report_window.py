import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev = close.shift(1)
    ret = close / prev - 1.0
    gap = bars["open"] / prev - 1.0

    # "Normal" levels use only days before the one being judged.
    usual_vol = ret.rolling(63, min_periods=40).std().shift(1)
    usual_volume = bars["volume"].rolling(63, min_periods=40).median().shift(1)

    # A report-like day: heavy volume plus an unusually large overnight gap.
    event = (
        (bars["volume"] > 1.6 * usual_volume) & (gap.abs() > 1.25 * usual_vol)
    ).astype(float)

    # For each of the last four quarters, was there such a day about that many
    # sessions before one of the next 8 sessions (or the last 2)?
    hits = pd.Series(0.0, index=bars.index)
    for lag in (63, 126, 189, 252):
        seen = event.shift(lag - 8).rolling(11, min_periods=1).max()
        hits = hits + seen.fillna(0.0)

    # Two or more matching quarters means a regular calendar, not random news.
    expected = hits >= 2

    # Coarse volatility sizing, so small changes do not cause trades.
    vol = ret.rolling(63, min_periods=40).std()
    size = pd.Series(1.0, index=bars.index)
    size[vol > 0.025] = 0.7
    size[vol > 0.04] = 0.4

    weight = pd.Series(np.where(expected, 1.0, 0.15), index=bars.index)
    signal = (weight * size).where(vol.notna(), 0.0)
    return signal.clip(0.0, 1.0).fillna(0.0)
