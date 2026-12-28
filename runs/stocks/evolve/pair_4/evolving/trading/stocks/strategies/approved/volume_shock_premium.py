import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]
    ret = close.pct_change()

    # Volume compared with this stock's own recent days only.
    vol_rank = volume.rolling(50, min_periods=50).rank(pct=True)

    # Quarterly expiry and index rebalance Fridays trade heavily for
    # mechanical reasons, so they carry no information about new attention.
    dates = pd.DatetimeIndex(bars.index)
    expiry = pd.Series(
        (dates.dayofweek == 4)
        & (dates.day >= 15)
        & (dates.day <= 21)
        & dates.month.isin([3, 6, 9, 12]),
        index=bars.index,
    )

    # Daily swing measured before today, so a shock does not hide itself.
    usual_swing = ret.rolling(60, min_periods=40).std().shift(1)
    crash = ret < -2.0 * usual_swing

    shock = (vol_rank >= 0.9) & ~expiry & ~crash
    recent_shock = shock.astype(float).rolling(20, min_periods=1).max()

    # A later high-volume crash cancels the premium for two weeks.
    bad_news = ((vol_rank >= 0.9) & crash).astype(float)
    recent_bad = bad_news.rolling(10, min_periods=1).max()

    target = 0.2 + 0.8 * recent_shock
    target = target.where(recent_bad == 0, 0.1)

    # Risk control: smaller positions in jumpy stocks and weak markets.
    stock_vol = ret.rolling(40, min_periods=30).std()
    size = (0.017 / stock_vol).clip(upper=1.0)
    # Coarse steps so that small volatility drifts do not cause trades.
    size = (size * 5).round() / 5

    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(150, min_periods=100).mean()
    market_scale = pd.Series(np.where(weak, 0.5, 1.0), index=bars.index)

    position = target * size * market_scale
    position = (position * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
