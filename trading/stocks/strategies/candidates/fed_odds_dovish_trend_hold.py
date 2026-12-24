"""fed_odds_dovish_trend_hold: Stocks in uptrends (close > 200d SMA) do best when Fed odds are not turning hawkish. Stay long unless hike odds exceed 15% or cut odds fall 15+ points in 10 days (hawkish repricing); step aside then."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    uptrend = close > sma200

    cut = bars["sig_poly_fed_cut"].ffill()
    hike = bars["sig_poly_fed_hike"].ffill().fillna(0.0)

    cut_chg = (cut - cut.shift(10)).fillna(0.0)

    hawkish = (hike > 0.15) | (cut_chg < -0.15)

    sig = (uptrend & ~hawkish).astype(float)
    sig[sma200.isna()] = 0.0
    return sig
