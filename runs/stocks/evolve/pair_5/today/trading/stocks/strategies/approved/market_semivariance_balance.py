import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Share of SPY's squared daily moves that came from up days (0 to 1).
    # It is scale-free: a calm and a wild market with the same balance score the same.
    mkt_ret = bars["mkt_close"].pct_change()
    sq = mkt_ret ** 2
    up_sq = sq.where(mkt_ret > 0, 0.0).where(mkt_ret.notna())

    total = sq.rolling(63, min_periods=63).sum()
    up = up_sq.rolling(63, min_periods=63).sum()
    share = up / total.replace(0.0, np.nan)

    # A short average stops the position flickering around the thresholds.
    share = share.rolling(5, min_periods=5).mean()

    # Flat when down days clearly dominate, full when the two sides are balanced or better.
    exposure = ((share - 0.43) / 0.08).clip(0.0, 1.0)
    exposure = (exposure * 4.0).round() / 4.0

    # Steady risk per name: smaller positions in wilder stocks.
    ret = bars["close"].pct_change()
    vol = ret.rolling(63, min_periods=63).std() * np.sqrt(252.0)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)
    # Coarse steps avoid paying costs for tiny resizes.
    size = (size * 5.0).round() / 5.0

    signal = exposure * size
    return signal.fillna(0.0).clip(0.0, 1.0)
