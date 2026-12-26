import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Ladder of closing-price channels. Each rung remembers its last break:
    # on after a close above the prior n-day high, off after a close below
    # the prior n/2-day low. All levels use earlier days only (shift(1)).
    rungs = []
    for n in (21, 42, 84, 168, 210):
        upper = close.rolling(n).max().shift(1)
        lower = close.rolling(n // 2).min().shift(1)
        state = pd.Series(np.nan, index=close.index)
        state[close > upper] = 1.0
        state[close < lower] = 0.0
        rungs.append(state.ffill().fillna(0.0))
    ladder = sum(rungs) / len(rungs)

    # Size to a fixed risk budget, using the higher of fast and slow volatility
    # so exposure is cut quickly and restored slowly.
    ret = close.pct_change()
    fast = ret.rolling(21).std()
    slow = ret.rolling(126, min_periods=63).std()
    vol = np.maximum(fast, slow) * math.sqrt(252)
    size = (0.18 / vol).clip(upper=1.0)

    # Upward breaks fail more often when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_up = mkt > mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(mkt_up, 1.0, 0.55), index=close.index)

    target = (size * (0.15 + 0.85 * ladder) * market).fillna(0.0).clip(0.0, 1.0)

    # No-trade band: ignore small changes in target to limit costs.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) > 0.07 or (want == 0.0 and held > 0.0):
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
