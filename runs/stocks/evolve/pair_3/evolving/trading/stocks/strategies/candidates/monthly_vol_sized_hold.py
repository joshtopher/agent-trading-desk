import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Hold every stock all the time; size depends only on its own volatility.
    idx = pd.DatetimeIndex(bars.index)

    ret = bars["close"].pct_change()
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    scale = (0.15 / vol).clip(upper=1.0)

    # Resize on the first session of each month to limit churn. This compares
    # today's month with the previous row only, so it uses no future data.
    month = pd.Series(idx.year * 12 + idx.month, index=bars.index)
    new_month = month != month.shift(1)

    # Start as soon as volatility can first be measured, not a month later.
    first = scale.notna() & (scale.notna().cumsum() == 1)
    signal = scale.where(new_month | first).ffill()

    return signal.fillna(0.0).clip(0.0, 1.0)
