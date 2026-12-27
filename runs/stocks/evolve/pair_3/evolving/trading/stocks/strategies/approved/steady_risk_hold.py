import numpy as np
import pandas as pd

VOL_WINDOW = 20    # days of returns used to measure each stock's risk
TARGET_VOL = 0.15  # annualised volatility each position aims for
STEP = 0.25        # position sizes move in these steps to limit churn


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()
    vol = ret.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std() * np.sqrt(252)

    size = (TARGET_VOL / vol).clip(upper=1.0)
    size = (size / STEP).round() * STEP

    return size.fillna(0.0).clip(0.0, 1.0)
