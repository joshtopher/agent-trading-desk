import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Volatility-contraction breakout with an ATR trailing stop.

    Every input at row t uses rows up to and including t only.
    """
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(20).mean()

    # Breakout: close above the highest close of the previous 63 days.
    breakout = close > close.shift(1).rolling(63).max()

    # Tight base: the 20-day range before today is narrow versus the stock's own past year.
    width = (high.rolling(20).max() - low.rolling(20).min()) / close
    width_prior = width.shift(1)
    tight = width_prior <= width_prior.rolling(252, min_periods=126).median()

    # Market regime with a small band to limit flip-flopping.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=150).mean()
    mkt_up = (mkt > mkt_avg) & (mkt_avg > mkt_avg.shift(20))
    mkt_broken = mkt < 0.97 * mkt_avg

    # Volatility sizing, fixed at entry so positions are not constantly retraded.
    vol = close.pct_change().rolling(63).std() * np.sqrt(252)

    c = close.to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    v = vol.to_numpy(dtype=float)
    brk = breakout.to_numpy(dtype=bool)
    tgt = tight.to_numpy(dtype=bool)
    up = mkt_up.to_numpy(dtype=bool)
    broken = mkt_broken.to_numpy(dtype=bool)

    out = np.zeros(len(c))
    size = 0.0
    peak = 0.0

    for i in range(len(c)):
        if size > 0.0:
            peak = max(peak, c[i])
            stopped = np.isfinite(a[i]) and c[i] < peak - 3.5 * a[i]
            if stopped or broken[i]:
                size = 0.0
        if size == 0.0 and brk[i] and up[i] and np.isfinite(a[i]) and np.isfinite(v[i]) and v[i] > 0:
            base = 1.0 if tgt[i] else 0.6
            size = base * min(1.0, 0.28 / v[i])
            peak = c[i]
        out[i] = size

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
