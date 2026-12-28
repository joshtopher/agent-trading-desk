import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: how OFTEN a stock ranks at either extreme matters, not which end.
    # No dip entries and no waiting for a trigger: the book stays invested.
    ext_21 = (bars["xs_rank_21"] - 0.5).abs() * 2.0
    ext_63 = (bars["xs_rank_63"] - 0.5).abs() * 2.0

    # Trailing averages only. A typical stock averages about 0.5.
    slow_21 = ext_21.rolling(189, min_periods=42).mean()
    slow_63 = ext_63.rolling(189, min_periods=42).mean()
    extremeness = pd.concat([slow_21, slow_63], axis=1).mean(axis=1)

    calm = ((0.66 - extremeness) / 0.30).clip(0.0, 1.0)
    stock_weight = (0.15 + 0.85 * calm).where(extremeness.notna(), 0.5)

    # Market overlay, using SPY closes up to today.
    mkt = bars["mkt_close"]
    mkt_ret = mkt.pct_change()
    mkt_vol = mkt_ret.rolling(30, min_periods=15).std() * np.sqrt(252)
    vol_scale = (0.17 / mkt_vol).clip(0.35, 1.0).fillna(0.7)

    trend_line = mkt.rolling(150, min_periods=50).mean()
    trend_scale = pd.Series(1.0, index=bars.index)
    trend_scale[mkt < trend_line] = 0.7

    target = (stock_weight * vol_scale * trend_scale).clip(0.0, 1.0)

    # Trade only when the target has moved enough, to keep costs low.
    values = target.fillna(0.0).to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.15:
            held = round(want * 10.0) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
