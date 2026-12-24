"""rsi_magic: long when a pile of hand-tuned conditions line up."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    change = close.pct_change()
    a = close.rolling(17).mean()
    b = close.rolling(43).mean()
    c = change.rolling(9).std()
    signal = (
        (close > a * 1.0137)
        & (a > b * 0.9981)
        & (c < 0.01873)
        & (change.rolling(3).sum() > -0.00412)
        & (bars["volume"] > bars["volume"].rolling(23).mean() * 1.217)
    )
    return signal.astype(float)
