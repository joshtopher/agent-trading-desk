import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejections relied on timing windows that left capital mostly idle.
    # This one stays invested and only changes how much is held.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()
    own = ret - mkt  # stock-specific part of each day's move

    # Signed variance balance: +1 = all variance from up days, -1 = all from down days
    up = own.clip(lower=0.0) ** 2
    down = own.clip(upper=0.0) ** 2
    up_sum = up.rolling(42, min_periods=30).sum()
    down_sum = down.rolling(42, min_periods=30).sum()
    total = (up_sum + down_sum).replace(0.0, np.nan)
    balance = (up_sum - down_sum) / total

    # Compare with the stock's own past year; before that history exists, use zero
    norm = balance.rolling(252, min_periods=126).mean().fillna(0.0)
    spread = balance.rolling(252, min_periods=126).std().fillna(0.25)
    z = ((balance - norm) / spread.replace(0.0, np.nan)).clip(-2.0, 2.0)

    # More weight when bad variance dominates
    tilt = (0.6 - 0.3 * z).fillna(0.6).clip(0.0, 1.0)
    tilt = tilt.ewm(span=10, adjust=False).mean()

    # Volatility-scaled size, reacting quickly to rising risk
    vol_fast = ret.rolling(21, min_periods=15).std()
    vol_slow = ret.rolling(63, min_periods=40).std()
    vol = pd.concat([vol_fast, vol_slow], axis=1).max(axis=1)
    size = (0.013 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    position = (size * tilt).fillna(0.0)
    # Coarse steps keep small wobbles from creating costly trades
    position = (position * 10.0).round() / 10.0
    return position.clip(0.0, 1.0)
