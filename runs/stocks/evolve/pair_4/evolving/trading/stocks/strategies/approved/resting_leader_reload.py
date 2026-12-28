import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Longer-run strength, relative to the other stocks
    leader = bars["xs_rank_126"] >= 0.6
    # A month-long pause relative to peers (not a one-day shock)
    resting = bars["xs_rank_21"] <= 0.4
    # The slide has stopped: price is back above its short average
    steadied = close > close.rolling(10, min_periods=10).mean()

    setup = (leader & resting & steadied).astype(float)
    # Once triggered, give the recovery about six weeks to play out
    active = setup.rolling(30, min_periods=1).max()
    # Abandon it if the stock stops being a leader at all
    broken = bars["xs_rank_126"] < 0.35
    active = active.where(~broken, 0.0)

    base = 0.30 + 0.60 * active

    # Risk sizing: smaller positions in jumpy stocks
    vol = ret.rolling(42, min_periods=20).std()
    vol_scale = (0.018 / vol).clip(upper=1.0).fillna(0.5)

    # Market state: trim when SPY is below its long average
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(150, min_periods=60).mean()
    mkt_scale = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    raw = (base * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # Step band: only move when the target changes enough, to limit costs
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if abs(target - held) >= 0.12:
            held = round(float(target), 1)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
