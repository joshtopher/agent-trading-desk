import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Breakout family: tilt a steady holding by the direction of the last
    break out of a volatility squeeze. Uses only data up to each day."""
    close = bars["close"]
    ret = close.pct_change()

    # A squeeze: recent volatility well below this stock's own usual level.
    vol_short = ret.rolling(15, min_periods=15).std()
    usual = vol_short.rolling(252, min_periods=60).median()
    squeeze = (vol_short < 0.8 * usual).astype(float)
    # Was there a squeeze in the 10 days before today?
    coiled = squeeze.rolling(10, min_periods=1).max().shift(1) > 0

    # Channel built from earlier closes only.
    prior_high = close.rolling(30, min_periods=30).max().shift(1)
    prior_low = close.rolling(30, min_periods=30).min().shift(1)

    event = pd.Series(np.nan, index=bars.index)
    event[coiled & (close > prior_high)] = 1.0
    event[coiled & (close < prior_low)] = -1.0
    # The release is assumed to matter for about two months.
    state = event.ffill(limit=40).fillna(0.0)

    tilt = pd.Series(0.65, index=bars.index)
    tilt[state > 0] = 1.0
    tilt[state < 0] = 0.25

    # Moderate size for wild names, in coarse steps to limit churn.
    vol_slow = ret.rolling(63, min_periods=40).std()
    size = (0.016 / vol_slow).clip(0.3, 1.0)
    size = (size * 10).round() / 10

    # Lighter when the whole market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    weak = mkt < 0.98 * mkt_avg
    market = pd.Series(np.where(weak, 0.65, 1.0), index=bars.index)

    position = (size * tilt * market).fillna(0.0)
    return position.clip(0.0, 1.0)
