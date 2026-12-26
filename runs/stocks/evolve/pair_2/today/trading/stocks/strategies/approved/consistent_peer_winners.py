import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    rank = bars["xs_rank_21"]

    # 1 = beat most peers that month, 0 = lagged most, 0.5 = middle (SPY)
    win = pd.Series(
        np.where(rank > 0.5, 1.0, np.where(rank < 0.5, 0.0, 0.5)),
        index=bars.index,
    ).where(rank.notna())

    # Eleven non-overlapping past months, leaving out the most recent one
    months = pd.concat([win.shift(21 * k) for k in range(1, 12)], axis=1)
    share = months.mean(axis=1).where(months.count(axis=1) >= 6)
    share = share.rolling(10, min_periods=1).mean().fillna(0.5)

    tilt = (1.0 + 3.5 * (share - 0.5)).clip(0.1, 2.0)

    # Size by the stock's own risk
    ret = close.pct_change()
    vol = ret.rolling(60, min_periods=20).std()
    base = (0.0085 / vol.replace(0.0, np.nan)).clip(upper=0.8)

    # Trim when the market is below its long average or unusually rough
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    trend = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    mkt_ret = mkt.pct_change()
    fast = mkt_ret.rolling(20, min_periods=10).std()
    slow = mkt_ret.rolling(252, min_periods=60).std()
    calm = (slow / fast.replace(0.0, np.nan)).clip(0.4, 1.0).fillna(1.0)

    target = (base * tilt * trend * calm).clip(0.0, 1.0).fillna(0.0)

    # Coarse steps keep small daily wiggles from turning into trades
    target = (target * 10).round() / 10
    return target.astype(float)
