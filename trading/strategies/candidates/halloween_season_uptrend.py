"""halloween_season_uptrend: Equities have historically earned most of their returns from November through April (the Halloween effect), so I hold only in those months.
I also require close above the 200d SMA, which sidesteps bear-market winters."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    month = pd.Series(pd.DatetimeIndex(bars.index).month, index=bars.index)
    season = (month >= 11) | (month <= 4)
    uptrend = close > sma200
    sig = (season & uptrend).astype(float)
    return sig.fillna(0.0)
