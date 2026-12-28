import numpy as np
import pandas as pd


def _audience_z(bars):
    """How unusual the recent Sunday-to-workday page view ratio is for this stock.

    Each bar carries the previous day's views, so a Monday bar holds Sunday's
    views and Tuesday to Friday bars hold Monday to Thursday views.
    """
    neutral = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" not in bars.columns:
        return neutral

    views = bars["sig_wiki_views"].astype(float)
    logv = np.log(views.where(views > 0))
    day = pd.Series(pd.DatetimeIndex(bars.index).dayofweek, index=bars.index)

    work = logv[(day >= 1) & (day <= 4)].dropna()
    sunday = logv[day == 0].dropna()
    if len(work) < 20 or len(sunday) < 26:
        return neutral

    # Typical workday level over the last month, known as of each date.
    work_level = work.rolling(20, min_periods=12).median()
    work_level = work_level.reindex(bars.index).ffill()

    gap = (sunday - work_level.reindex(sunday.index)).dropna()
    # Clip single news weekends so one event does not dominate the average.
    center = gap.rolling(52, min_periods=26).median()
    gap = gap.clip(lower=center - 0.6, upper=center + 0.6)

    recent = gap.rolling(13, min_periods=9).mean()
    norm = gap.rolling(52, min_periods=26).mean()
    spread = gap.rolling(52, min_periods=26).std()
    z = (recent - norm) / (spread / 2.0).replace(0.0, np.nan)

    return z.reindex(bars.index).ffill().fillna(0.0)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    z = _audience_z(bars)
    tilt = 0.75 - 0.25 * z.clip(-1.0, 1.0)

    # Hysteresis: move only when the target differs clearly from what is held.
    held = []
    current = 0.75
    for target in tilt.to_numpy():
        if abs(target - current) >= 0.15:
            current = float(target)
        held.append(current)
    position = pd.Series(held, index=bars.index)

    mkt = bars["mkt_close"].astype(float)
    mret = mkt.pct_change()
    vol = mret.rolling(20, min_periods=20).std()
    usual = vol.rolling(252, min_periods=60).median()
    ratio = vol / usual

    # Two-threshold switches keep the market overlay from flickering.
    trend = mkt / mkt.rolling(200, min_periods=100).mean()
    stressed = pd.Series(np.nan, index=bars.index)
    stressed[ratio > 1.5] = 1.0
    stressed[ratio < 1.2] = 0.0
    stressed = stressed.ffill().fillna(0.0)

    weak = pd.Series(np.nan, index=bars.index)
    weak[trend < 0.98] = 1.0
    weak[trend > 1.01] = 0.0
    weak = weak.ffill().fillna(0.0)

    scale = (1.0 - 0.3 * stressed) * (1.0 - 0.25 * weak)
    return (position * scale).clip(0.0, 1.0).fillna(0.0)
