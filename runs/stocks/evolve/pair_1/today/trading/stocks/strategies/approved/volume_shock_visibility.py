import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested and size by the high-volume return premium.
    # No entry timing on price dips or calendar windows.
    close = bars["close"]
    volume = bars["volume"].astype(float)

    # Where today's volume sits within the stock's own last 50 days (past only).
    pct = volume.rolling(50, min_periods=50).rank(pct=True)
    high = (pct >= 0.90).astype(float)
    low = (pct <= 0.10).astype(float)

    # Net share of shock days over about a month.
    shock = (high - low).rolling(20, min_periods=20).mean().fillna(0.0)
    tilt = (0.60 + 1.8 * shock).clip(0.15, 1.0)

    # Risk scaling: smaller positions in jumpy stocks and turbulent markets.
    vol = close.pct_change().rolling(63, min_periods=20).std()
    stock_scale = (0.018 / vol).clip(0.35, 1.0).fillna(0.5)

    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=21).std()
    mkt_scale = (0.011 / mkt_vol).clip(0.35, 1.0).fillna(0.7)

    target = (tilt * stock_scale * mkt_scale).clip(0.0, 1.0)

    # Coarse steps keep turnover, and so costs, low.
    target = (target * 8.0).round() / 8.0
    return target.fillna(0.0)
