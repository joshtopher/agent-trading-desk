import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Own each stock according to the age of its six-month momentum.

    A trend is born when the 126-day return rises above +3% and dies when it
    falls below -3% (the gap stops flickering around zero). Young trends get
    the most weight, which fades as they mature. Stocks without a live trend
    keep a small core. All weights shrink when the stock's own volatility is
    high. Everything uses data up to and including day t.
    """
    close = bars["close"].astype(float)

    momentum = close / close.shift(126) - 1.0

    values = momentum.to_numpy()
    stage = np.full(len(values), 0.4)  # weight before any history exists
    alive = False
    age = 0

    for i, m in enumerate(values):
        if np.isnan(m):
            continue
        if not alive and m > 0.03:
            alive = True
            age = 0
        elif alive and m < -0.03:
            alive = False

        if alive:
            age += 1
            # Full weight for the first quarter, then fade to 0.45 by two years.
            fade = min(max(age - 63, 0) / 441.0, 1.0)
            stage[i] = 1.0 - 0.55 * fade
        else:
            stage[i] = 0.25

    daily = close.pct_change()
    fast_vol = daily.rolling(21, min_periods=15).std()
    slow_vol = daily.rolling(126, min_periods=40).std()
    vol = np.maximum(fast_vol, slow_vol) * np.sqrt(252.0)

    # Cap each holding's risk at about 24% annualised.
    risk_scale = (0.24 / vol).clip(upper=1.0).fillna(0.5)

    target = pd.Series(stage, index=bars.index) * risk_scale

    # Trade only when the target has moved enough to be worth the cost.
    held = np.zeros(len(target))
    current = 0.0
    for i, t in enumerate(target.to_numpy()):
        if np.isfinite(t) and abs(t - current) >= 0.1:
            current = t
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
