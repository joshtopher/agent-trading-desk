"""relative_strength_line_uptrend: A stock whose price ratio to SPY is above its own 50d average is leading the market, and leaders tend to keep leading.
Hold only while the ratio leads, the stock is above its 200d SMA and above its 50d SMA; otherwise stay flat."""

import numpy as np
import pandas as pd
import pandas
import math


def generate_signals(bars):
    close = bars["close"]
    mkt = bars["mkt_close"]
    ratio = close / mkt
    ratio_ma = ratio.rolling(50).mean()
    leading = ratio > ratio_ma
    sma200 = close.rolling(200).mean()
    sma50 = close.rolling(50).mean()
    uptrend = (close > sma200) & (close > sma50)
    mkt_ok = mkt > mkt.rolling(100).mean()
    sig = (leading & uptrend & mkt_ok).astype(float)
    sig = sig.where(ratio_ma.notna() & sma200.notna(), 0.0)
    return sig.fillna(0.0).clip(0.0, 1.0)
