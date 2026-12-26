import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev = close.shift(1)

    # True range as a fraction of the prior close (includes overnight gaps)
    true_high = np.maximum(bars["high"], prev)
    true_low = np.minimum(bars["low"], prev)
    tr = ((true_high - true_low) / prev).replace([np.inf, -np.inf], np.nan)

    # The stock's normal range, measured before today
    normal = tr.rolling(126, min_periods=60).median().shift(1)

    # A shock is a day far wider than normal, in either direction
    shock = (tr > 2.5 * normal).fillna(False).to_numpy()

    idx = np.arange(len(bars), dtype=float)
    last = pd.Series(np.where(shock, idx, np.nan), index=bars.index).ffill()
    age = pd.Series(idx, index=bars.index) - last

    # The yardstick is the normal range as it stood before the latest shock
    before = pd.Series(np.where(shock, normal, np.nan), index=bars.index).ffill()
    ratio = tr.rolling(5).mean() / before.replace(0.0, np.nan)

    # +1 when ranges are back near normal, -1 when they remain very wide
    state = ((1.5 - ratio) / 0.4).clip(-1.0, 1.0)

    # Judge only once the 5-day window no longer holds the shock day; fade later
    fade = ((63.0 - age) / 21.0).clip(0.0, 1.0)
    state = state.where(age >= 6, 0.0) * fade
    state = state.fillna(0.0)
    tilt = state.where(state < 0, state * 0.8) * 0.7

    # Broad core, sized by the stock's own risk
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=40).std()
    core = 0.42 * (0.018 / vol).clip(0.4, 1.4)

    # Trim when the market is below its long average
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    scale = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    target = (core * (1.0 + tilt) * scale).clip(0.0, 1.0).fillna(0.0)

    # Hold the position until the target moves enough, to limit costs
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.08 or want == 0.0:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
