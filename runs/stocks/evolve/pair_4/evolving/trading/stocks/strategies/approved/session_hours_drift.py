import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)

    # Split each day's move: only the open-to-close part drives the signal.
    intraday = np.log(close / open_).replace([np.inf, -np.inf], np.nan)
    # Limit single-day outliers so one news day cannot dominate the drift.
    typical = intraday.rolling(63, min_periods=42).std()
    clipped = intraday.clip(lower=-3 * typical, upper=3 * typical)

    # t-statistic of the intraday drift over about nine months.
    roll = clipped.rolling(189, min_periods=126)
    t_stat = roll.mean() / roll.std() * np.sqrt(roll.count())

    # Neutral half weight when the drift is flat or history is short.
    strength = (0.5 + 0.45 * t_stat).clip(0.0, 1.0).fillna(0.5)
    strength = strength.rolling(10, min_periods=1).mean()

    # Size down jumpy stocks (total return risk, including overnight gaps).
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std() * math.sqrt(252)
    risk = (0.25 / vol).clip(0.3, 1.0).fillna(0.5)

    # Mild trim when the market is below its long average.
    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (strength * risk * regime).fillna(0.0).clip(0.0, 1.0)

    # Trade only when the target has moved materially, to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.15 or (want < 0.05 and held > 0.0):
            held = 0.0 if want < 0.05 else float(want)
        out[i] = held

    return pd.Series(out, index=bars.index)
