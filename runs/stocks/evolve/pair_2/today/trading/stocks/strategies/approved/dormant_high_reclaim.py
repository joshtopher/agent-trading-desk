import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    # A new 1-year closing high (only once a full year of history exists).
    year_high = close.rolling(252, min_periods=252).max()
    known = year_high.notna()
    new_high = (known & (close >= year_high)).astype(float)

    # "Dormant": no 1-year high in the previous 126 sessions, all of them observable.
    quiet_before = new_high.shift(1).rolling(126, min_periods=126).sum() == 0
    observable = known.astype(float).shift(1).rolling(126, min_periods=126).sum() == 126
    event = (new_high == 1.0) & quiet_before & observable

    # Sessions since the latest reclaim, and the price level at which it happened.
    pos = pd.Series(np.arange(len(close), dtype=float), index=close.index)
    age = pos - pos.where(event).ffill()
    level = close.where(event).ffill()

    daily = close.pct_change()
    vol = daily.rolling(63, min_periods=21).std()

    # The reclaim stays live for six months unless price falls well back under it.
    cushion = (2.5 * vol * np.sqrt(21)).clip(0.05, 0.25)
    failed_now = (close < level * (1.0 - cushion)).astype(float)
    # Once failed, it stays failed until the next reclaim.
    episode = event.astype(int).cumsum()
    failed = failed_now.groupby(episode).cummax()
    live = (age <= 126) & (failed == 0)

    # Risk sizing: calmer stocks get more.
    size = (0.018 / vol).clip(0.35, 1.0)

    target = pd.Series(0.45, index=close.index)
    target = target.where(~live, 1.0)
    target = target * size

    # Trim everything when the market is below its long average.
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    target = target.where(~weak, target * 0.6)

    target = (target * 10).round() / 10
    target = target.where(vol.notna(), 0.0)
    return target.fillna(0.0).clip(0.0, 1.0)
