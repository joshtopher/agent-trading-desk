import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    prev = close.shift(1)

    # Range narrowness compared with the stock's own past year.
    width = close.rolling(20).std() / close.rolling(20).mean()
    width_rank = width.rolling(252, min_periods=120).rank(pct=True)
    # A squeeze must have been present in the days before the break.
    squeezed = (width_rank.shift(1).rolling(10, min_periods=1).min() <= 0.25)

    breakout = (close > prev.rolling(20).max()) & squeezed

    true_range = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(20).mean()

    # Volatility sizing in coarse steps, to limit small trades.
    vol = close.pct_change().rolling(60, min_periods=20).std()
    size = (0.018 / vol).clip(0.4, 1.0)
    size = ((size * 5).round() / 5).fillna(0.4)

    # Slow market brake with a band so it does not flicker.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(150, min_periods=50).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[mkt > mkt_avg * 1.01] = 1.0
    state[mkt < mkt_avg * 0.98] = 0.0
    state = state.ffill().fillna(1.0)

    c = close.to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    b = breakout.to_numpy(dtype=bool)
    s = size.to_numpy(dtype=float)
    m = state.to_numpy(dtype=float)

    out = np.zeros(len(c))
    active = False
    peak = 0.0
    held = 0
    entry_size = 0.0
    for i in range(len(c)):
        if active:
            held += 1
            peak = max(peak, c[i])
            if c[i] < peak - 3.0 * a[i] or held >= 80:
                active = False
        if not active and b[i] and np.isfinite(a[i]):
            active = True
            peak = c[i]
            held = 0
            entry_size = s[i]

        core = 0.3 * s[i] if m[i] > 0.5 else 0.15 * s[i]
        if active:
            top = entry_size if m[i] > 0.5 else 0.5 * entry_size
            out[i] = max(core, top)
        else:
            out[i] = core

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
