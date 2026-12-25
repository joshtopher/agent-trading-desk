import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: be invested by default. The last failed ideas waited in cash for
    # a special entry window and earned too little; here only a broken trend
    # reduces the position.
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(21, min_periods=21).mean()

    # Re-entry level: the highest close of the previous 30 days.
    reentry = close.shift(1).rolling(30, min_periods=30).max()

    c = close.to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    r = reentry.to_numpy(dtype=float)

    width = 4.0
    state = np.ones(len(c))
    stop = np.nan
    holding = True
    for i in range(len(c)):
        if not np.isfinite(c[i]) or not np.isfinite(a[i]):
            state[i] = 1.0 if holding else 0.0
            continue
        candidate = c[i] - width * a[i]
        if holding:
            if np.isfinite(stop) and c[i] < stop:
                holding = False
                stop = np.nan
            else:
                # The stop only moves up while the position is held.
                stop = candidate if not np.isfinite(stop) else max(stop, candidate)
        elif np.isfinite(r[i]) and c[i] > r[i]:
            holding = True
            stop = candidate
        state[i] = 1.0 if holding else 0.0

    # Size by the stock's own slow volatility so wild names do not dominate.
    ret = close.pct_change()
    vol = ret.rolling(126, min_periods=40).std() * np.sqrt(252)
    size = (0.22 / vol).clip(lower=0.2, upper=1.0)
    size = (size * 10).round() / 10

    # A small residual stays on after a stop, limiting churn and missed rebounds.
    trend = pd.Series(state, index=bars.index)
    signal = size * (0.15 + 0.85 * trend)
    return signal.fillna(0.0).clip(0.0, 1.0)
