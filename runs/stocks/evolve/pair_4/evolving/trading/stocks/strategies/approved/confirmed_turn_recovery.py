import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    mkt = bars["mkt_close"]

    # Pullback depth from the 63-day closing high, in units of the stock's monthly volatility
    vol = close.pct_change().rolling(63, min_periods=40).std()
    peak = close.rolling(63, min_periods=40).max()
    trough = close.rolling(10, min_periods=10).min()
    depth = (1.0 - trough / peak) / (vol * math.sqrt(21))

    # The turn: a close above the highs of the three previous days
    turn = close > high.shift(1).rolling(3).max()
    setup = (depth >= 1.0) & turn & (close < peak)

    # Market health: SPY above its 100-day average, or within 4% of its 100-day high
    mkt_avg = mkt.rolling(100, min_periods=60).mean()
    mkt_peak = mkt.rolling(100, min_periods=60).max()
    healthy = (mkt > mkt_avg) | (mkt > 0.96 * mkt_peak)

    # Each stock's size is trimmed when it is unusually volatile
    size = (0.018 / vol).clip(upper=1.0).fillna(0.0)
    size = (size * 4).round() / 4

    c = close.to_numpy(dtype=float)
    s = setup.to_numpy(dtype=bool)
    ok = healthy.to_numpy(dtype=bool)
    lo = trough.to_numpy(dtype=float)
    pk = peak.to_numpy(dtype=float)
    sz = size.to_numpy(dtype=float)

    out = np.zeros(len(c))
    held = False
    stop = 0.0
    target = 0.0
    age = 0
    weight = 0.0

    for i in range(len(c)):
        if held:
            age += 1
            # Leave on a failed turn, a full recovery, or after 30 days
            if c[i] < stop or c[i] >= target or age >= 30:
                held = False
        elif s[i]:
            held = True
            stop = lo[i]
            target = pk[i]
            age = 0
            weight = sz[i]

        if held:
            # Recovery trades are halved while the market is weak
            out[i] = weight if ok[i] else 0.5 * weight
        elif ok[i]:
            out[i] = 0.25 * sz[i]

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
