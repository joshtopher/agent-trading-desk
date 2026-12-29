import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Salience-theory tilt: fade the pull of a stock's most eye-catching days.

    Each day in the last month is scored by how far the stock's return stood
    out from the market's. Days are weighted by their salience rank, and the
    gap between that weighted mean return and the plain mean is the distortion.
    A positive gap (standout days were up) means less; a negative gap, more.
    Every input at day t uses only bars up to and including t.
    """
    window = 21
    decay = 0.7

    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()
    salience = (ret - mkt).abs() / (ret.abs() + mkt.abs() + 0.02)

    n = len(bars)
    distortion = np.full(n, np.nan)
    r = ret.to_numpy(dtype=float)
    s = salience.to_numpy(dtype=float)
    weights = decay ** np.arange(window)
    weights = weights / weights.sum()

    for t in range(window - 1, n):
        rw = r[t - window + 1 : t + 1]
        sw = s[t - window + 1 : t + 1]
        if not (np.isfinite(rw).all() and np.isfinite(sw).all()):
            continue
        spread = rw.std()
        if sw.max() < 1e-9 or spread < 1e-9:
            # the market itself never stands out from the market
            distortion[t] = 0.0
            continue
        order = np.argsort(-sw, kind="stable")
        distortion[t] = (np.dot(weights, rw[order]) - rw.mean()) / spread

    distortion = pd.Series(distortion, index=bars.index)
    tilt = (0.6 - 0.9 * distortion).clip(0.1, 1.0)

    # Risk sizing only: keep a very jumpy stock from dominating the account.
    vol = ret.rolling(63, min_periods=42).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    target = (tilt * size).rolling(5, min_periods=1).mean()

    # Trade only on a meaningful change, to keep costs down.
    values = target.to_numpy(dtype=float)
    out = np.zeros(n)
    held = 0.0
    for t in range(n):
        v = values[t]
        if np.isfinite(v) and abs(v - held) >= 0.1:
            held = v
        out[t] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
