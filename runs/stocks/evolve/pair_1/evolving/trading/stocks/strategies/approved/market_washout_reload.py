import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Stock volatility (annualised); size falls as risk rises
    vol = close.pct_change().rolling(42, min_periods=20).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Market washout: SPY was at least 6% under its 6-month high in the last 2 months
    mkt_dd = mkt / mkt.rolling(126, min_periods=40).max() - 1.0
    washed = (mkt_dd.rolling(42, min_periods=1).min() <= -0.06).astype(float)

    # Turn: share of the last 5 days SPY closed above its 15-day average
    above = (mkt > mkt.rolling(15, min_periods=15).mean()).astype(float)
    turn = above.rolling(5, min_periods=1).mean()
    reload_state = washed * turn

    # How far this stock is marked down, measured in units of its own volatility
    stock_dd = close / close.rolling(126, min_periods=40).max() - 1.0
    depth = (-stock_dd / vol.replace(0.0, np.nan)).clip(lower=0.0, upper=1.0)

    target = size * (0.40 + reload_state * (0.25 + 0.35 * depth))

    # Coarse steps keep turnover and costs low
    target = (target * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
