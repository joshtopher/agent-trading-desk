"""vol_compression_trend_hold: Uptrends (close>200d SMA and >50d SMA) with calming volatility (20d vol <= 60d vol) tend to persist with low risk.
Stay long only while price is within 8% of its 60d high; otherwise sit in cash to cap drawdown."""

import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ret = close.pct_change()
    sma200 = close.rolling(200).mean()
    sma50 = close.rolling(50).mean()
    vol20 = ret.rolling(20).std()
    vol60 = ret.rolling(60).std()
    high60 = close.rolling(60).max()

    uptrend = (close > sma200) & (close > sma50)
    calm = vol20 <= vol60
    near_high = close >= 0.92 * high60

    sig = (uptrend & calm & near_high).astype(float)
    sig = sig.where(sma200.notna(), 0.0)
    return sig.fillna(0.0).clip(0.0, 1.0)
