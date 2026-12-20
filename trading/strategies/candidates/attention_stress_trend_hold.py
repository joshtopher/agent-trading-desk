"""attention_stress_trend_hold: Stay long in uptrends (close > 200d SMA) to keep the equity drift, but step aside when Wikipedia views surge (>1.8x 90d median) while price is under its 20d mean. Re-enter once attention calms and price regains the 20d mean."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    sma20 = close.rolling(20).mean()
    views = bars["sig_wiki_views"] if "sig_wiki_views" in bars.columns else pd.Series(np.nan, index=bars.index)
    med90 = views.rolling(90, min_periods=40).median()
    avg3 = views.rolling(3, min_periods=1).mean()
    ratio = avg3 / med90

    stress_on = ((ratio > 1.8) & (close < sma20)).fillna(False).values
    calm_back = ((ratio < 1.3) | ratio.isna()).values & (close > sma20).fillna(False).values
    uptrend = (close > sma200).fillna(False).values

    n = len(close)
    out = np.zeros(n)
    stressed = False
    for i in range(n):
        if stressed:
            if calm_back[i]:
                stressed = False
        elif stress_on[i]:
            stressed = True
        out[i] = 1.0 if (uptrend[i] and not stressed) else 0.0
    return pd.Series(out, index=bars.index)
