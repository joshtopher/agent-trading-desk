import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Price impact: size of the daily move per dollar traded (lower = deeper market).
    dollar = (close * bars["volume"]).replace(0, np.nan)
    impact = ret.abs() / dollar

    # Medians keep one news day from dominating either window.
    recent = impact.rolling(42, min_periods=30).median()
    usual = impact.rolling(252, min_periods=126).median()
    ratio = np.log(recent.replace(0, np.nan) / usual.replace(0, np.nan))

    # +1 = clearly deeper than usual, -1 = clearly thinner; neutral while unknown.
    depth = (-ratio / 0.35).clip(-1.0, 1.0).fillna(0.0)
    base = 0.6 + 0.35 * depth

    # Lighter in wild names so no single stock drives the account.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    risk = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    # Mild trim when the whole market is below its long average.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(weak, 0.65, 1.0), index=bars.index)

    target = (base * risk * market).clip(0.0, 1.0)

    # No-trade band: only move when the target has drifted enough.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if np.isfinite(want) and abs(want - held) >= 0.12:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
