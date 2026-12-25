import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: exposure is held all the time and only its size changes,
    # so returns do not depend on catching a narrow entry window.
    close = bars["close"].where(bars["close"] > 0)
    high = bars["high"].where(bars["high"] > 0)
    low = bars["low"].where(bars["low"] > 0)

    ret = np.log(close / close.shift(1))

    # Parkinson estimate of the variance travelled inside each session
    range_var = np.log(high / low) ** 2 / (4.0 * math.log(2.0))
    # Variance actually delivered from close to close
    net_var = ret ** 2

    inside = range_var.rolling(21, min_periods=15).sum()
    delivered = net_var.rolling(21, min_periods=15).sum()

    # High value: much travel inside the day, little lasting movement
    churn = np.log(inside.where(inside > 0) / delivered.where(delivered > 0))

    base = churn.rolling(252, min_periods=126).mean()
    spread = churn.rolling(252, min_periods=126).std()
    z = ((churn - base) / spread.where(spread > 0)).clip(-2.0, 2.0)
    z = z.fillna(0.0)

    tilt = (0.6 - 0.25 * z).clip(0.1, 1.0)

    # Keep each name's risk contribution modest to limit drawdowns
    vol = ret.rolling(63, min_periods=20).std()
    scale = (0.018 / vol.where(vol > 0)).clip(upper=1.0)

    target = (tilt * scale).ewm(span=5, adjust=False, ignore_na=True).mean()
    # Coarse steps avoid paying costs for tiny adjustments
    target = (target * 10.0).round() / 10.0

    return target.where(vol.notna(), 0.0).fillna(0.0).clip(0.0, 1.0)
