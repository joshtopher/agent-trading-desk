import numpy as np
import pandas as pd


def _stop_state(close, unit, k):
    """1.0 while in an up leg, 0.0 while in a down leg; uses only past and current bars."""
    n = len(close)
    state = np.zeros(n)
    long_leg = True
    extreme = np.nan
    for i in range(n):
        c = close[i]
        u = unit[i]
        if not np.isfinite(c) or not np.isfinite(u):
            state[i] = 0.0
            continue
        if not np.isfinite(extreme):
            extreme = c
        # distance is a multiple of the stock's usual daily range, as a fraction of price
        width = min(k * u, 0.45)
        if long_leg:
            extreme = max(extreme, c)
            if c < extreme * (1.0 - width):
                long_leg = False
                extreme = c
        else:
            extreme = min(extreme, c)
            if c > extreme * (1.0 + width):
                long_leg = True
                extreme = c
        state[i] = 1.0 if long_leg else 0.0
    return state


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    prev = close.shift(1)

    true_range = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    # slow average of the daily range relative to price
    unit = (true_range / close).ewm(span=42, min_periods=21).mean()

    c = close.to_numpy()
    u = unit.to_numpy()
    ladder = (
        _stop_state(c, u, 3.5)
        + _stop_state(c, u, 5.5)
        + _stop_state(c, u, 8.0)
    ) / 3.0
    ladder = pd.Series(ladder, index=bars.index)

    # hold less of wilder stocks so no single name dominates the drawdown
    vol = close.pct_change().rolling(63, min_periods=21).std()
    size = (0.017 / vol).clip(lower=0.3, upper=1.0)

    # mild cut while the whole market is below its long average
    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    throttle = pd.Series(np.where(mkt < mkt_avg, 0.7, 1.0), index=bars.index)

    position = ladder * size * throttle
    # coarse steps avoid paying costs for tiny resizes
    position = (position * 8.0).round() / 8.0
    return position.fillna(0.0).clip(0.0, 1.0)
