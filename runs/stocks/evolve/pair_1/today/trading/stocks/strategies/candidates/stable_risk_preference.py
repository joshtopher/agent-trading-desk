import numpy as np
import pandas as pd

# Premise: uncertainty about risk ("volatility of volatility"). This differs from
# holding low-volatility names: what matters is how much the risk level moves
# around relative to its own average, not how high it is.
# The previous rejected ideas sat mostly in cash waiting for short-lived setups;
# this one stays invested and only changes slowly how much of each name it holds.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    # Daily variance from the high-low range plus the overnight gap (past data only).
    prev_close = close.shift(1)
    gap = np.log(bars["open"] / prev_close)
    spread = np.log(high / low)
    day_var = (spread ** 2) / (4.0 * np.log(2.0)) + gap ** 2
    day_var = day_var.replace([np.inf, -np.inf], np.nan)

    # Monthly volatility, then how unstable it was over the past year.
    month_vol = np.sqrt(day_var.rolling(21, min_periods=15).mean())
    mean_vol = month_vol.rolling(252, min_periods=126).mean()
    std_vol = month_vol.rolling(252, min_periods=126).std()
    instability = std_vol / mean_vol.replace(0.0, np.nan)

    # 1 = very steady risk, 0 = very erratic risk; neutral until there is history.
    steadiness = ((0.65 - instability) / 0.35).clip(0.0, 1.0).fillna(0.5)
    steadiness = steadiness.ewm(span=10, adjust=False).mean()

    # Modest risk scaling so that wild names do not dominate the account.
    slow_vol = np.sqrt(day_var.ewm(span=63, adjust=False, min_periods=21).mean())
    size = (0.017 / slow_vol.replace(0.0, np.nan)).clip(0.2, 1.0).fillna(0.4)

    target = size * (0.2 + 0.8 * steadiness)

    # Coarse steps keep turnover and costs low.
    target = (target * 8.0).round() / 8.0
    return target.fillna(0.0).clip(0.0, 1.0)
