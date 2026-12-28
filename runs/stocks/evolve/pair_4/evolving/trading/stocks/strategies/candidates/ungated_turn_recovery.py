import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]

    window = 63   # quarter: volatility, peak and longest holding time
    short = 10    # low of the pullback
    turn_days = 3
    min_depth = 1.0
    base = 0.25   # permanent holding

    # Pullback depth from the quarterly closing high, in units of monthly volatility
    vol = close.pct_change().rolling(window, min_periods=short).std()
    peak = close.rolling(window, min_periods=short).max()
    trough = close.rolling(short, min_periods=short).min()
    depth = (1.0 - trough / peak) / (vol * math.sqrt(21))  # 21 = trading days a month

    # The turn: a close above the highs of the previous few days
    turn = close > high.shift(1).rolling(turn_days).max()
    setup = (depth >= min_depth) & turn & (close < peak)

    c = close.to_numpy(dtype=float)
    s = setup.to_numpy(dtype=bool)
    lo = trough.to_numpy(dtype=float)
    pk = peak.to_numpy(dtype=float)

    out = np.full(len(c), base)
    held = False
    stop = 0.0
    target = 0.0
    age = 0

    for i in range(len(c)):
        if held:
            age += 1
            # Leave on a failed turn, a full recovery, or after a quarter
            if c[i] < stop or c[i] >= target or age >= window:
                held = False
        elif s[i]:
            held = True
            stop = lo[i]
            target = pk[i]
            age = 0

        if held:
            out[i] = 1.0

    return pd.Series(out, index=bars.index)
