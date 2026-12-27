import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Hold every stock; only its own volatility reduces the position.
    idx = pd.DatetimeIndex(bars.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)

    # Flat until there is enough history to measure volatility.
    ret = bars["close"].pct_change()
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    scale = (0.25 / vol).clip(upper=1.0)

    # Resize on the first session of each month to limit churn.
    # Compares with the previous row only, so no later dates are used.
    month = pd.Series(idx.year * 12 + idx.month, index=bars.index)
    new_month = month != month.shift(1)
    # Before the first month boundary with a valid volatility, use the
    # first available value rather than waiting.
    first_valid = scale.notna() & scale.shift(1).isna()
    signal = scale.where(new_month | first_valid).ffill()

    return signal.fillna(0.0).clip(0.0, 1.0)
