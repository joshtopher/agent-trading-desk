import numpy as np
import pandas as pd

BASE_LEVEL = 0.5     # exposure for a calm stock
VOL_DAYS = 63        # stock volatility window
VOL_TARGET = 0.30    # annualised volatility at which size is full


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)

    # Stock risk sizing, refreshed on the first session of each month to save costs.
    returns = bars["close"].pct_change()
    vol = returns.rolling(VOL_DAYS, min_periods=VOL_DAYS // 3).std() * np.sqrt(252.0)
    month_num = pd.Series(idx.year * 12 + idx.month, index=bars.index)
    new_month = month_num != month_num.shift(1)
    monthly_vol = vol.where(new_month).ffill()
    size = (VOL_TARGET / monthly_vol).clip(upper=1.0).fillna(BASE_LEVEL)

    return (BASE_LEVEL * size).clip(0.0, 1.0).fillna(0.0)
