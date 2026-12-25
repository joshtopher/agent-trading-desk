import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Time-series momentum, skipping the most recent month, volatility-sized.

    Unlike the earlier rejected ideas, this does not wait for dips or calendar
    windows: it stays invested and only varies how much it holds.
    """
    close = bars["close"].astype(float)
    log_close = np.log(close)
    daily = log_close.diff()

    # Long-window volatility, used to judge how large a past move really was.
    slow_vol = daily.rolling(126, min_periods=42).std()

    skip = 21
    strengths = []
    for horizon in (63, 126, 252):
        move = log_close.shift(skip) - log_close.shift(horizon)
        z = move / (slow_vol * np.sqrt(horizon - skip))
        strengths.append((0.5 + 0.6 * z).clip(0.0, 1.0))

    # Mean of whichever horizons have enough history; neutral before any do.
    strength = pd.concat(strengths, axis=1).mean(axis=1).fillna(0.5)

    # Volatility sizing: blend a fast and a slow estimate to limit churn.
    fast_vol = daily.rolling(21, min_periods=21).std()
    vol = (0.5 * fast_vol + 0.5 * slow_vol) * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    # Market regime from SPY's own twelve-month return (six months early on).
    mkt = bars["mkt_close"].astype(float)
    mkt_year = mkt / mkt.shift(252) - 1.0
    mkt_half = mkt / mkt.shift(126) - 1.0
    mkt_trend = mkt_year.fillna(mkt_half)
    regime = pd.Series(np.where(mkt_trend < 0, 0.6, 1.0), index=bars.index)

    # A small floor keeps a stake in weak names so sharp rebounds are not missed.
    target = size * (0.15 + 0.85 * strength) * regime

    # Smooth and round to coarse steps so costs are not paid on noise.
    target = target.rolling(5, min_periods=1).mean()
    target = (target * 20).round() / 20

    return target.fillna(0.0).clip(0.0, 1.0)
