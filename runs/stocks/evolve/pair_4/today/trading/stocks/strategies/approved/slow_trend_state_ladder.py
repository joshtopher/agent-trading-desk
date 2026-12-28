import numpy as np
import pandas as pd
import math


def _state(x: pd.Series, band: pd.Series) -> pd.Series:
    """1 once x rises above +band, 0 once it falls below -band, else hold.
    0.5 until the first decision. Uses only current and past rows."""
    raw = pd.Series(np.nan, index=x.index)
    raw[x > band] = 1.0
    raw[x < -band] = 0.0
    return raw.ffill().fillna(0.5)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    logp = np.log(close)
    ret = logp.diff()

    vol = ret.rolling(63, min_periods=20).std()
    daily = vol.fillna(0.02).clip(lower=0.005)

    slow = logp.ewm(span=200, adjust=False, min_periods=60).mean()
    mid = logp.ewm(span=50, adjust=False, min_periods=30).mean()

    # Three views of the same slow trend, each with a noise buffer
    # scaled to the stock's own daily swings.
    above = _state(logp - slow, 1.0 * daily)
    cross = _state(mid - slow, 0.5 * daily)
    slope = _state(slow - slow.shift(21), 0.25 * daily)
    score = (above + cross + slope) / 3.0

    # Smaller positions in riskier names, so no few stocks drive the account.
    annual = daily * math.sqrt(252)
    size = (0.28 / annual).clip(upper=1.0)

    target = (0.10 + 0.90 * score) * size

    # Trade only when the target moves materially.
    values = target.fillna(0.0).to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, t in enumerate(values):
        if i == 0 or abs(t - held) >= 0.15:
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
