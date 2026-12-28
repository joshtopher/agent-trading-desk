import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    # Width of the recent 15-day range, ranked against this stock's own past year.
    top = high.rolling(15).max()
    bottom = low.rolling(15).min()
    width = (top - bottom) / close
    width_pct = width.rolling(252, min_periods=126).rank(pct=True)

    # A squeeze counts if the range was tight at any point in the prior 5 days.
    was_tight = (width_pct.shift(1) < 0.3).astype(float).rolling(5, min_periods=1).max() > 0

    up = was_tight & (close > top.shift(1))
    down = was_tight & (close < bottom.shift(1))

    # The latest release decides the state, which expires after 40 sessions.
    event = pd.Series(np.nan, index=bars.index)
    event[up] = 1.0
    event[down] = -1.0
    state = event.ffill(limit=40).fillna(0.0)

    tilt = pd.Series(0.65, index=bars.index)
    tilt[state > 0] = 1.0
    tilt[state < 0] = 0.25

    # Market turbulence throttle (uses SPY closes up to today only).
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.ewm(span=20, min_periods=10).std() * np.sqrt(252)
    throttle = (0.15 / mkt_vol).clip(lower=0.3, upper=1.0).fillna(0.6)

    raw = (tilt * throttle).clip(0.0, 1.0)

    # Only trade when the target moves enough, to keep costs low.
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, target in enumerate(values):
        if np.isfinite(target) and abs(target - held) >= 0.15:
            held = float(target)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
