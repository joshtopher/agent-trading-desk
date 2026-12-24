"""quiet_attention_uptrend_hold: Uptrending stocks (close above 50d and 200d SMA) whose Wikipedia views are at or below their 60d median are under-the-radar and drift up calmly.
Step aside when attention runs hot, which tends to mark crowded, volatile phases."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    views = bars["sig_wiki_views"]
    recent = views.rolling(5).mean()
    base = views.rolling(60).median()
    quiet = recent <= base
    trend = (close > sma200) & (close > sma50)
    sig = (trend & quiet).astype(float)
    sig = sig.where(views.notna() & base.notna() & sma200.notna(), 0.0)
    return sig.fillna(0.0)
