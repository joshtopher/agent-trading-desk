"""fed_odds_shock_regime_hold: Stay long when the stock and SPY are both above their 200d SMAs, to keep the equity drift. Step aside when Polymarket Fed odds shift sharply (hike odds up 10+ pts or cut odds up 25+ pts in 10 days), because policy shocks mark stress regimes."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    stock_up = close > close.rolling(200).mean()
    mkt_up = mkt > mkt.rolling(200).mean()

    hike = bars["sig_poly_fed_hike"] if "sig_poly_fed_hike" in bars else pd.Series(np.nan, index=bars.index)
    cut = bars["sig_poly_fed_cut"] if "sig_poly_fed_cut" in bars else pd.Series(np.nan, index=bars.index)

    hike_chg = hike - hike.shift(10)
    cut_chg = cut - cut.shift(10)

    # NaN changes compare False, so missing odds data means no shock
    hike_shock = (hike_chg > 0.10) | (hike > 0.30)
    cut_shock = cut_chg > 0.25

    # shock regime persists 10 days after the last shock day
    shock = (hike_shock | cut_shock).astype(float)
    in_shock = shock.rolling(10, min_periods=1).max() > 0

    long = stock_up & mkt_up & ~in_shock
    return long.astype(float).fillna(0.0)
