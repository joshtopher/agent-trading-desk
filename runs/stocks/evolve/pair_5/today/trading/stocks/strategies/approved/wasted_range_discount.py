import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no in/out market timing, no dips, no breakouts. Stay broadly invested
    # and tilt each stock by how cleanly its daily ranges resolve, ignoring direction.
    o = bars["open"]
    h = bars["high"]
    low = bars["low"]
    c = bars["close"]

    body = (c - o).abs()
    span = (h - low).clip(lower=0)
    # Guard against bad prints where the body exceeds the high-low range.
    span = pd.Series(np.maximum(span.values, body.values), index=bars.index)

    efficiency = body.rolling(42, min_periods=30).sum() / span.rolling(
        42, min_periods=30
    ).sum().replace(0, np.nan)

    # Where today's reading sits within the stock's own past year (past data only).
    standing = efficiency.rolling(252, min_periods=126).rank(pct=True)
    standing = standing.rolling(10, min_periods=1).mean().fillna(0.5)

    tilt = 0.2 + 0.8 * standing

    # Plain risk sizing so that wild names do not dominate the account.
    vol = c.pct_change().rolling(42, min_periods=20).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0, np.nan)).clip(upper=1.0).fillna(0.5)

    raw = (tilt * size).clip(0.0, 1.0)

    # Coarse steps with a no-trade band to keep costs low.
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, target in enumerate(values):
        if np.isfinite(target) and abs(target - held) >= 0.12:
            held = float(target)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
