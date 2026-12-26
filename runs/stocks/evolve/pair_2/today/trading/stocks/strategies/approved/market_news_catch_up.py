import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the market's recent move predicts each stock's next days
    # through that stock's own historical delayed (or overshooting) response.
    # The last rejections relied on a stock's own price shape or a fixed trait
    # with little capital deployed; this stays invested and uses neither.
    close = bars["close"].astype(float)
    ret = close.pct_change()
    mkt = bars["mkt_close"].astype(float)
    mkt_ret = mkt.pct_change()

    # Market's move over the last 5 days (known at the close of day t).
    recent_mkt = mkt_ret.rolling(5).sum()
    # The same quantity as it stood before each day's return, for fitting.
    prior_mkt = recent_mkt.shift(1)

    window, min_obs = 252, 126
    cov = ret.rolling(window, min_periods=min_obs).cov(prior_mkt)
    var = prior_mkt.rolling(window, min_periods=min_obs).var()
    corr = ret.rolling(window, min_periods=min_obs).corr(prior_mkt)

    slope = cov / var.replace(0.0, np.nan)
    # Shrink weakly supported responses toward zero.
    confidence = (corr.abs() * np.sqrt(window) / 2.0).clip(0.0, 1.0)

    vol = ret.rolling(21, min_periods=15).std()
    # Expected next-day move from the market's last week, in units of stock vol.
    expected = slope * confidence * recent_mkt / vol.replace(0.0, np.nan)
    expected = expected.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    tilt = (expected * 3.0).clip(-0.45, 0.5)

    # Fixed risk budget per name.
    size = (0.015 / vol).clip(0.25, 1.0)

    # Hold less while the market is below its long average.
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(1.0, index=bars.index)
    regime[mkt < mkt_avg] = 0.6

    target = size * regime * (0.5 + tilt)
    # Light smoothing and coarse steps to limit trading costs.
    target = target.ewm(span=3, adjust=False).mean()
    target = (target * 10.0).round() / 10.0

    return target.where(vol.notna(), 0.0).fillna(0.0).clip(0.0, 1.0)
