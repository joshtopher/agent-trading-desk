import numpy as np
import pandas as pd

VOL_WINDOW = 20      # about one month of sessions
TARGET_VOL = 0.15    # roughly the market's long-run annual volatility
STEPS = 4            # size moves in quarters to limit churn


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Fully long in normal markets; scale down in proportion as SPY's recent
    # volatility rises above its usual level. Uses only data up to each day.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(VOL_WINDOW).std() * np.sqrt(252)

    size = (TARGET_VOL / mkt_vol).clip(upper=1.0)
    size = (size * STEPS).round() / STEPS

    return size.fillna(0.0).clip(0.0, 1.0)
