import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Six-month closing-high breakout with a volatility-scaled trailing stop."""
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(20).mean()

    # Highest close of the previous 126 days, excluding today
    prior_high = close.shift(1).rolling(126).max()
    ann_vol = close.pct_change().rolling(63).std() * np.sqrt(252)

    mkt_avg = mkt.rolling(150).mean()
    mkt_up = mkt > mkt_avg

    c = close.to_numpy()
    a = atr.to_numpy()
    ph = prior_high.to_numpy()
    v = ann_vol.to_numpy()
    up = mkt_up.to_numpy()

    out = np.zeros(len(bars))
    size = 0.0
    peak = 0.0

    for i in range(len(bars)):
        if np.isnan(c[i]) or np.isnan(a[i]):
            out[i] = size
            continue

        if size > 0.0:
            peak = max(peak, c[i])
            # Wide stop in a healthy market, tight stop in a weak one
            width = 5.0 if up[i] else 2.5
            if c[i] < peak - width * a[i]:
                size = 0.0
        elif up[i] and not np.isnan(ph[i]) and not np.isnan(v[i]) and v[i] > 0:
            if c[i] > ph[i]:
                # Sized once at entry, then held, to keep turnover low
                size = float(min(1.0, 0.25 / v[i]))
                peak = c[i]

        out[i] = size

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
