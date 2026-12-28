import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = np.log(close / close.shift(1))
    mret = np.log(mkt / mkt.shift(1))
    excess = ret - mret

    # month_sum at row s covers excess returns s-20..s
    month_sum = excess.rolling(21, min_periods=18).sum()

    # For each past year k, the 21 sessions that followed "today" k years ago.
    # The shift is 252*k - 21 > 0, so only past rows are read.
    echoes = pd.concat(
        [month_sum.shift(252 * k - 21) for k in (1, 2, 3)], axis=1
    )
    echo = echoes.mean(axis=1)
    noise = excess.rolling(252, min_periods=126).std() * math.sqrt(21)
    z = (echo / noise.replace(0.0, np.nan)).fillna(0.0)
    # smooth so that one unusual day a year ago does not flip the position
    z = z.rolling(5, min_periods=1).mean()

    # Seasonal tilt around a broadly invested base
    tilt = 0.65 + 0.35 * np.tanh(2.0 * z)

    # Size down volatile stocks
    vol = ret.rolling(63, min_periods=21).std() * math.sqrt(252)
    size = (0.28 / vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.6)

    # Market risk throttle
    mvol_fast = mret.rolling(21, min_periods=10).std() * math.sqrt(252)
    calm = (0.15 / mvol_fast.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.7)
    trend = mkt.rolling(150, min_periods=50).mean()
    weak = (mkt < trend).astype(float)
    market = calm * (1.0 - 0.3 * weak)

    raw = (tilt * size * market).clip(0.0, 1.0).fillna(0.0)

    # Only trade when the target moves far enough, to keep costs low
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i in range(len(values)):
        target = values[i]
        if abs(target - held) >= 0.15:
            held = round(target * 10) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
