import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Market: how erratic is SPY's volatility? Logs make this independent of its level.
    mkt_ret = np.log(bars["mkt_close"]).diff()
    short_vol = mkt_ret.rolling(10, min_periods=10).std()
    log_vol = np.log(short_vol.where(short_vol > 0))
    vol_of_vol = log_vol.diff(5).rolling(63, min_periods=42).std()

    # Judge it against its own trailing two years (past and current values only).
    rank = vol_of_vol.rolling(504, min_periods=126).rank(pct=True)
    rank = rank.rolling(5, min_periods=1).mean()

    # Fully invested when predictable, flat when very erratic.
    market_exposure = ((0.85 - rank) / 0.40).clip(0.0, 1.0)

    # Plain risk sizing so that wild names do not dominate the account.
    stock_vol = bars["close"].pct_change().rolling(63, min_periods=21).std()
    size = (0.018 / stock_vol.where(stock_vol > 0)).clip(0.35, 1.0)

    # Coarse steps limit small, costly adjustments.
    target = (market_exposure * size * 4.0).round() / 4.0
    return target.fillna(0.0).clip(0.0, 1.0)
