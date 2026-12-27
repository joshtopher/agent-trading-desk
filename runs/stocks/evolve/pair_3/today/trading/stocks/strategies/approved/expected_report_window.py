import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the announcement premium. Report dates are not given, so they are
    # inferred from each stock's own past: large moves on heavy volume that
    # recur on a quarterly (about 63 session) rhythm.
    close = bars["close"]
    ret = close.pct_change()
    gap = bars["open"] / close.shift(1) - 1.0

    # Each day's shock is measured against the period before it.
    usual_sd = ret.rolling(63, min_periods=40).std().shift(1)
    usual_vol = bars["volume"].rolling(63, min_periods=40).median().shift(1)
    move = np.maximum(gap.abs(), ret.abs()) / usual_sd.replace(0.0, np.nan)
    heavy = bars["volume"] / usual_vol.replace(0.0, np.nan)
    shock = ((move > 2.0) & (heavy > 1.6)).astype(float)
    shock[usual_sd.isna() | usual_vol.isna()] = np.nan

    # For each of the past four quarters: was there a shock in the stretch that
    # lines up with the next 10 sessions? All shifts are positive (past only).
    ahead = 10
    near = shock.rolling(ahead, min_periods=ahead).max()
    hits = pd.concat([near.shift(63 * k - ahead) for k in range(1, 5)], axis=1)
    count = hits.sum(axis=1, min_count=2)
    seen = hits.notna().sum(axis=1)
    share = (count / seen.replace(0, np.nan)).fillna(0.0)

    size = pd.Series(0.45, index=bars.index)
    size[share >= 0.5] = 0.65
    size[share >= 0.75] = 1.0

    # Risk control: lighter in wild names and in a weak market.
    ann_vol = ret.rolling(42, min_periods=20).std() * np.sqrt(252)
    scale = (0.28 / ann_vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.6)

    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market_mult = pd.Series(np.where(weak, 0.65, 1.0), index=bars.index)

    target = (size * scale * market_mult).clip(0.0, 1.0)

    # No-trade band to limit costs.
    out = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target.to_numpy()):
        if np.isfinite(want) and abs(want - held) >= 0.12:
            held = float(want)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
