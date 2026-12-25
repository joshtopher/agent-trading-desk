import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested by default (no waiting in cash for a narrow entry
    # window). The only information used for timing is how price leaves an
    # unusually narrow trading range.
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    base_len = 20
    max_hold = 40

    # The base is the 20 days BEFORE today, so today's bar can break out of it.
    upper = high.rolling(base_len).max().shift(1)
    lower = low.rolling(base_len).min().shift(1)
    mid = (upper + lower) / 2.0

    # How narrow that base is compared with this stock's own past year.
    width = (upper - lower) / close.shift(1)
    width_rank = width.rolling(252, min_periods=126).rank(pct=True)
    tight = width_rank <= 0.35

    up_break = (tight & (close > upper)).to_numpy()
    down_break = (tight & (close < lower)).to_numpy()
    c = close.to_numpy(dtype=float)
    m = mid.to_numpy(dtype=float)

    state = np.zeros(len(bars))
    side = 0
    level = np.nan
    age = 0
    for i in range(len(bars)):
        if up_break[i] and side != 1:
            side, level, age = 1, m[i], 0
        elif down_break[i] and side != -1:
            side, level, age = -1, m[i], 0
        elif side != 0:
            age += 1
            failed = (side == 1 and c[i] < level) or (side == -1 and c[i] > level)
            if failed or age >= max_hold:
                side = 0
        state[i] = side
    state = pd.Series(state, index=bars.index)

    tilt = pd.Series(0.45, index=bars.index)
    tilt[state > 0] = 1.0
    tilt[state < 0] = 0.15

    # Size by the stock's own risk so that no single name dominates the account.
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    scale = (0.25 / vol).clip(lower=0.25, upper=1.0)

    position = (tilt * scale).rolling(3, min_periods=1).mean()
    # Coarse steps avoid paying costs for tiny daily resizing.
    position = (position * 20).round() / 20
    return position.fillna(0.0).clip(0.0, 1.0)
