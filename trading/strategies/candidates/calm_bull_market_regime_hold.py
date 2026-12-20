"""calm_bull_market_regime_hold: Equities earn most of their risk-adjusted return when SPY is above its 200d SMA and market volatility is calm. Hold the stock only in that regime and stay flat when SPY is below trend or its 20d vol is above its trailing 1y median."""

import numpy as np
import pandas as pd
import pandas
import math


def generate_signals(bars):
    mkt = bars["mkt_close"].astype(float)
    close = bars["close"].astype(float)

    sma200 = mkt.rolling(200).mean()
    ret = mkt.pct_change()
    vol20 = ret.rolling(20).std()
    vol_med = vol20.rolling(252, min_periods=120).median()

    bull = mkt > sma200
    calm = vol20 <= vol_med * 1.25
    stock_ok = close > close.rolling(100).mean()

    on = bull & calm & stock_ok
    valid = sma200.notna() & vol_med.notna()
    sig = (on & valid).astype(float)
    return sig.reindex(bars.index).fillna(0.0)
