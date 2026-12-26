import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: a selective signal that is mostly in cash can earn
    # enough after costs. Here the account stays broadly invested and the
    # signal only tilts the size.
    close = bars["close"]
    ret = close.pct_change()

    # Volatility known before each day, used to define a "sharp" drop
    prior_vol = ret.rolling(63, min_periods=40).std().shift(1)
    drop = (ret < -prior_vol).astype(float)

    # For a drop that happened 10 days ago: did any close since then get back
    # to the level before the drop? Uses only closes up to today.
    horizon = 10
    event = drop.shift(horizon).fillna(0.0)
    level_before = close.shift(horizon + 1)
    best_since = close.rolling(horizon, min_periods=horizon).max()
    repaired = ((best_since >= level_before).astype(float)) * event

    n_events = event.rolling(504, min_periods=126).sum()
    n_repaired = repaired.rolling(504, min_periods=126).sum()

    # Shrink toward a typical repair rate so few events don't dominate
    typical = 0.55
    weight = 10.0
    rate = (n_repaired + weight * typical) / (n_events + weight)
    habit = ((rate - typical) / 0.10).clip(-1.0, 1.0).fillna(0.0)

    # How deep is the current 5-day dip, in units of the stock's own risk
    move5 = close / close.shift(5) - 1.0
    dip = (-move5 / (prior_vol * np.sqrt(5.0))).clip(0.0, 2.0) / 2.0
    dip = dip.fillna(0.0)

    core = 0.50 + 0.28 * habit + 0.35 * dip * habit.clip(lower=0.0)

    # Smaller positions in riskier stocks
    vol = ret.rolling(42, min_periods=20).std()
    size = (0.018 / vol).clip(0.35, 1.0).fillna(0.5)

    # Trim when the market is rough
    mkt = bars["mkt_close"]
    mkt_ret = mkt.pct_change()
    below_trend = mkt < mkt.rolling(200, min_periods=100).mean()
    mkt_fast = mkt_ret.rolling(21, min_periods=15).std()
    mkt_slow = mkt_ret.rolling(252, min_periods=100).std()
    stressed = mkt_fast > 1.3 * mkt_slow

    market = pd.Series(1.0, index=bars.index)
    market[below_trend] *= 0.7
    market[stressed] *= 0.7

    target = (core * size * market).clip(0.0, 1.0)

    # Smooth and use coarse steps to limit turnover costs
    target = target.rolling(3, min_periods=1).mean()
    target = (target * 10.0).round() / 10.0

    return target.fillna(0.0).clip(0.0, 1.0)
