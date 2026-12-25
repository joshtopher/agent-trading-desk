import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: that a timed entry (dip or calendar window) pays enough
    # to sit mostly in cash. This stays invested and only sizes the holding.
    close = bars["close"]
    ret = close.pct_change()

    # How far the stock travels through the peer ranking from one quarter to the
    # next, averaged over a year. Only the distance counts, not winner or loser.
    rank = bars["xs_rank_63"]
    move = (rank - rank.shift(63)).abs()
    mobility = move.rolling(252, min_periods=126).mean()

    # Two unrelated ranks differ by about one third on average.
    tilt = (0.55 + 4.0 * (0.33 - mobility)).clip(0.15, 1.0)
    tilt = tilt.fillna(0.5)

    # Risk control: scale by the stock's own volatility and by the market's.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=15).std() * np.sqrt(252)
    mkt_scale = (0.16 / mkt_vol.replace(0.0, np.nan)).clip(lower=0.35, upper=1.0)

    target = (tilt * size * mkt_scale).fillna(0.0)

    # Coarse steps and a short average keep turnover and costs low.
    target = target.rolling(5, min_periods=1).mean()
    target = (target * 10.0).round() / 10.0
    return target.clip(0.0, 1.0)
