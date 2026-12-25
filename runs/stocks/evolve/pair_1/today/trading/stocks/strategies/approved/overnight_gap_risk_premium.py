import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that a narrow entry window (a dip, a date) pays after costs.
    # This stays invested and only changes size slowly.
    open_ = bars["open"]
    close = bars["close"]

    gap = np.log(open_ / close.shift(1))
    session = np.log(close / open_)

    # Cap single moves at 4 typical daily moves (known the day before),
    # so one report day does not dominate the share for months.
    daily = np.log(close / close.shift(1))
    cap = 4.0 * daily.rolling(126, min_periods=40).std().shift(1)
    gap_c = gap.clip(lower=-cap, upper=cap)
    session_c = session.clip(lower=-cap, upper=cap)

    gap_var = (gap_c ** 2).rolling(126, min_periods=63).sum()
    session_var = (session_c ** 2).rolling(126, min_periods=63).sum()
    total = (gap_var + session_var).replace(0.0, np.nan)
    share = gap_var / total

    # Level: comparable across stocks. History: against the stock's own past.
    level = ((share - 0.20) / 0.30).clip(0.0, 1.0)
    history = share.rolling(504, min_periods=126).rank(pct=True)
    history = history.fillna(0.5)
    score = 0.6 * level + 0.4 * history

    # Size by total volatility, using the higher of fast and slow estimates.
    vol_fast = daily.rolling(21, min_periods=15).std()
    vol_slow = daily.rolling(126, min_periods=63).std()
    vol = np.maximum(vol_fast, vol_slow) * np.sqrt(252.0)
    scale = (0.17 / vol.replace(0.0, np.nan)).clip(0.0, 1.0)

    target = (0.15 + 0.85 * score) * scale

    # Smooth and step the position to keep turnover and costs low.
    target = target.ewm(span=10, adjust=False).mean()
    target = (target * 10.0).round() / 10.0

    return target.where(share.notna(), 0.0).fillna(0.0).clip(0.0, 1.0)
