import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Slow market state: full exposure in an uptrend, a quarter in a downtrend.
    # Treated as an uptrend until there is enough history for the average.
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_up = (mkt >= mkt_avg) | mkt_avg.isna()
    level = pd.Series(np.where(mkt_up.values, 1.0, 0.25), index=bars.index)

    # Stock risk sizing, refreshed only on the first session of each month to save costs.
    vol = close.pct_change().rolling(63, min_periods=21).std() * np.sqrt(252.0)
    month_num = pd.Series(idx.year * 12 + idx.month, index=bars.index)
    new_month = month_num != month_num.shift(1)
    monthly_vol = vol.where(new_month).ffill()
    size = (0.30 / monthly_vol).clip(lower=0.25, upper=1.0).fillna(0.5)

    signal = level * size
    return signal.clip(0.0, 1.0).fillna(0.0)
