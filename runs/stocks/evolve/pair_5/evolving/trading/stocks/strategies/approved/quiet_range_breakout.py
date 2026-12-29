import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Volatility-squeeze breakout: flat by default, long after an upward
    break from an unusually narrow range, out on an ATR trailing stop."""
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(20, min_periods=20).mean()

    # Width of the 20-day range, compared with its own past year.
    width = (high.rolling(20).max() - low.rolling(20).min()) / close
    narrow = width < width.rolling(252, min_periods=126).median()
    # The squeeze must come before the breakout day.
    was_narrow = narrow.astype(float).shift(1).rolling(10, min_periods=1).max() > 0

    prior_high = close.shift(1).rolling(30, min_periods=30).max()
    breakout = (close > prior_high) & was_narrow

    # Size is set once at entry, to avoid churning the position every day.
    daily_vol = close.pct_change().rolling(63, min_periods=40).std()
    size = (0.018 / daily_vol).clip(upper=1.0)

    # A weak market halves new entries rather than blocking them.
    mkt = bars["mkt_close"]
    mkt_weak = mkt < mkt.rolling(150, min_periods=100).mean()
    size = size.where(~mkt_weak, size * 0.5)

    c = close.to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    b = breakout.to_numpy(dtype=bool)
    s = size.to_numpy(dtype=float)

    out = np.zeros(len(bars))
    held = 0.0
    peak = 0.0
    age = 0
    for i in range(len(bars)):
        if held > 0.0:
            age += 1
            peak = max(peak, c[i])
            stopped = np.isfinite(a[i]) and c[i] < peak - 3.5 * a[i]
            # A breakout that has gone nowhere for months is released.
            stale = age >= 126 and c[i] < peak * 0.97
            if stopped or stale:
                held = 0.0
            elif b[i]:
                age = 0
        elif b[i] and np.isfinite(s[i]) and np.isfinite(a[i]):
            held = float(s[i])
            peak = c[i]
            age = 0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
