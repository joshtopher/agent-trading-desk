import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejects assumed that sitting mostly in cash and timing
    # short windows pays after costs. This one stays invested and changes
    # size slowly, so there is no entry timing at all.
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Beta from the past year, then the part of each day the market cannot explain.
    beta = ret.rolling(252, min_periods=126).cov(mkt) / mkt.rolling(252, min_periods=126).var()
    resid = ret - beta * mkt

    # Residual drift from about 12 months ago to 1 month ago, as a t-statistic.
    past = resid.shift(21)
    mean = past.rolling(231, min_periods=105).mean()
    std = past.rolling(231, min_periods=105).std()
    count = past.rolling(231, min_periods=105).count()
    # SPY has no residual by construction; treat it as neutral.
    std = std.where(std > 1e-5)
    score = (mean / std * np.sqrt(count)).clip(-2.0, 2.0).fillna(0.0)

    # Broad core, tilted toward positive residual drift.
    tilt = (0.55 + 0.30 * score).clip(0.05, 1.0)

    # Equalise risk across names and calm down in turbulent spells.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.20 / vol).clip(upper=1.0)

    target = (tilt * size).fillna(0.0)

    # Smooth and move in coarse steps to keep turnover and costs low.
    target = target.rolling(10, min_periods=1).mean()
    target = (target * 10).round() / 10

    return target.clip(0.0, 1.0)
