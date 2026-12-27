import numpy as np
import pandas as pd

VOL_WINDOW = 60
TARGET_VOL = 0.2
TREND_WINDOW = 200
DEFENSIVE = 0.3


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)
    month = pd.Series(idx.year * 12 + idx.month, index=bars.index)
    # First session of each month, known from today and the previous row only.
    new_month = month != month.shift(1)

    # Stock risk size, refreshed monthly to limit churn.
    vol = bars["close"].pct_change().rolling(VOL_WINDOW).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=1.0)
    size = size.where(new_month).ffill().fillna(DEFENSIVE)

    # Market trend, checked daily so a crash is cut without waiting for month end.
    mkt = bars["mkt_close"]
    average = mkt.rolling(TREND_WINDOW, min_periods=VOL_WINDOW).mean()
    regime = pd.Series(np.where(mkt < average, DEFENSIVE, 1.0), index=bars.index)

    return (size * regime).fillna(0.0).clip(0.0, 1.0)
