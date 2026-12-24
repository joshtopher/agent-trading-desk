"""fed_uncertainty_scaled_trend: Stocks in uptrends (close > 200d SMA) earn the drift, but markets are jumpy when the Fed outcome is a coin flip. Scale exposure down when Polymarket odds are uncertain (cut/hike near 50%) and when 20d vol is high."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    trend = (close > sma200) & (bars["mkt_close"] > bars["mkt_close"].rolling(200).mean())

    cut = bars["sig_poly_fed_cut"].fillna(0.0).clip(0, 1)
    hike = bars["sig_poly_fed_hike"].fillna(0.0).clip(0, 1)
    p = np.maximum(cut, hike)
    # 0 when the outcome is near-certain, 1 when it is a coin flip
    unc = 4.0 * p * (1.0 - p)
    unc = unc.rolling(5, min_periods=1).mean()

    ret = close.pct_change()
    vol20 = ret.rolling(20).std()
    vol_hi = vol20.rolling(252, min_periods=60).quantile(0.8)
    calm = (vol20 <= vol_hi).fillna(True)

    size = 1.0 - 0.6 * unc
    size = size.where(calm, size * 0.5)
    size = (size * 4).round() / 4  # coarse steps keep trading low

    sig = size.where(trend, 0.0)
    sig = sig.fillna(0.0).clip(0.0, 1.0)
    sig[sma200.isna()] = 0.0
    return sig
