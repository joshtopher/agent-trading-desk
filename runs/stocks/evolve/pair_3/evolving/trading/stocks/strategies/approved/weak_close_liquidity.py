import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    # Where each day closed within its range: 0 = at the low, 1 = at the high.
    span = (high - low).replace(0, np.nan)
    location = ((close - low) / span).clip(0.0, 1.0).fillna(0.5)

    # Core size falls with the stock's own volatility. The faster of the two
    # estimates is used so that size shrinks quickly in a crash.
    ret = close.pct_change()
    vol_fast = ret.rolling(21, min_periods=10).std()
    vol_slow = ret.rolling(126, min_periods=20).std()
    vol = pd.concat([vol_fast, vol_slow], axis=1).max(axis=1)
    core = (0.011 / vol.replace(0, np.nan)).clip(0.1, 0.7)

    # Average close location over the last four days.
    pressure = location.rolling(4, min_periods=4).mean()

    # State: +1 after sustained weak closes, -1 after sustained strong closes.
    # It ends once closes return to the middle of the range or after 7 days.
    states = np.zeros(len(bars))
    state = 0
    age = 0
    for i, p in enumerate(pressure.to_numpy()):
        if np.isnan(p):
            state, age = 0, 0
        elif p < 0.30:
            state, age = 1, 0
        elif p > 0.72:
            state, age = -1, 0
        elif state != 0:
            age += 1
            if age >= 7 or (state == 1 and p > 0.55) or (state == -1 and p < 0.45):
                state, age = 0, 0
        states[i] = state

    tilt = pd.Series(states, index=bars.index).map({1.0: 1.45, 0.0: 1.0, -1.0: 0.75})
    target = (core * tilt).clip(0.0, 1.0)

    # Coarse steps avoid paying costs for tiny volatility changes.
    target = (target * 10).round() / 10
    return target.fillna(0.0)
