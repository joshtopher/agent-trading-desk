import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Market state known at each close: slow trend (with a buffer) x turbulence.
    gap = mkt / mkt.rolling(150, min_periods=50).mean() - 1.0
    trend = pd.Series(np.nan, index=bars.index)
    trend[gap > 0.01] = 1.0
    trend[gap < -0.01] = 0.0
    trend = trend.ffill().fillna(1.0)

    mvol = mret.rolling(21, min_periods=15).std()
    ratio = mvol / mvol.rolling(252, min_periods=63).median()
    rough = pd.Series(np.nan, index=bars.index)
    rough[ratio > 1.1] = 1.0
    rough[ratio < 0.9] = 0.0
    rough = rough.ffill().fillna(0.0)

    state = 2.0 * trend + rough

    # Next-day return against the market, in units of the stock's own noise.
    vol = ret.rolling(63, min_periods=20).std()
    z = ((ret - mret) / vol.shift(1).replace(0.0, np.nan)).clip(-4.0, 4.0)
    prior_state = state.shift(1)

    # For today's state, the t-statistic of past days that began in that state.
    score = pd.Series(0.0, index=bars.index)
    for s in (0.0, 1.0, 2.0, 3.0):
        x = z.where(prior_state == s)
        window = x.rolling(756, min_periods=40)
        n = window.count()
        t_stat = window.mean() / window.std().replace(0.0, np.nan) * np.sqrt(n)
        score = score.where(state != s, t_stat)

    score = (score / 2.0).clip(-1.0, 1.0).fillna(0.0)

    # Always hold something; tilt by the state record, lighter for wild names.
    size = (0.018 / vol).clip(upper=1.0).fillna(0.5)
    target = (0.60 + 0.40 * score) * size
    target = target.ewm(span=10, adjust=False).mean().clip(0.0, 1.0)

    # No-trade band to limit costs.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if np.isfinite(v) and abs(v - held) > 0.12:
            held = float(v)
        out[i] = held

    return pd.Series(out, index=bars.index)
