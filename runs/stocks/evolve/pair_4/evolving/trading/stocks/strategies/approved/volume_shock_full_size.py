import numpy as np
import pandas as pd

WINDOW = 50          # days of history for "usual" volume and price swing
VOLUME_RANK = 0.9    # volume in the top tenth of its own recent days
CRASH_SWINGS = 2.0   # a fall this many usual daily swings is bad news
HOLD_DAYS = 20       # how long a shock, good or bad, keeps counting
MARKET_WINDOW = 150  # market trend average


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]
    ret = close.pct_change()

    vol_rank = volume.rolling(WINDOW, min_periods=WINDOW).rank(pct=True)
    heavy = vol_rank >= VOLUME_RANK

    # Quarterly expiry and index rebalance Fridays (third Friday) trade
    # heavily for mechanical reasons. This is a calendar fact, not a setting.
    dates = pd.DatetimeIndex(bars.index)
    expiry = pd.Series(
        (dates.dayofweek == 4)
        & (dates.day >= 15)
        & (dates.day <= 21)
        & dates.month.isin([3, 6, 9, 12]),
        index=bars.index,
    )

    # Daily swing measured before today, so a shock does not hide itself.
    usual_swing = ret.rolling(WINDOW, min_periods=WINDOW).std().shift(1)
    crash = ret < -CRASH_SWINGS * usual_swing

    shock = heavy & ~expiry & ~crash
    recent_shock = shock.astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    # A high-volume crash cancels the premium.
    bad_news = (heavy & crash).astype(float)
    recent_bad = bad_news.rolling(HOLD_DAYS, min_periods=1).max()

    position = recent_shock.where(recent_bad == 0, 0.0)

    # Half size when the market is below its trend.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(MARKET_WINDOW, min_periods=MARKET_WINDOW).mean()
    position = position.where(~weak, position * 0.5)

    return position.fillna(0.0).clip(0.0, 1.0)
