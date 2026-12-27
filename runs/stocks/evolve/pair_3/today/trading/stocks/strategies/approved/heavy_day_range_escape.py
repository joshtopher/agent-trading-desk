import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Tilt by which side of the busiest recent session's range price last escaped.

    Every value at row t uses rows up to and including t only.
    """
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    volume = np.nan_to_num(bars["volume"].to_numpy(dtype=float))
    n = len(bars)
    lookback = 63

    # +1 after a close above the reference range, -1 after a close below it.
    state = np.zeros(n)
    side = 0.0
    for t in range(lookback, n):
        start = t - lookback
        # busiest session before today
        j = start + int(np.argmax(volume[start:t]))
        if close[t] > high[j]:
            side = 1.0
        elif close[t] < low[j]:
            side = -1.0
        state[t] = side

    idx = bars.index
    tilt = pd.Series(state, index=idx).rolling(5, min_periods=1).mean()
    base = 0.55 + 0.35 * tilt

    # Lighter in wild names.
    ret = bars["close"].pct_change()
    vol = ret.rolling(42, min_periods=20).std()
    risk_scale = (0.018 / vol).clip(lower=0.35, upper=1.0).fillna(0.6)

    # Modest trim when the whole market is below its long average.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(weak, 0.7, 1.0), index=idx)

    target = (base * risk_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs.
    values = target.to_numpy()
    out = np.zeros(n)
    held = 0.0
    for t in range(n):
        if abs(values[t] - held) >= 0.12:
            held = values[t]
        out[t] = held

    return pd.Series(out, index=idx)
