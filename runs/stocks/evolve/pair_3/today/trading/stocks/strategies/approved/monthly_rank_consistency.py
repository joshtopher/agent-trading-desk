import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    rank = bars["xs_rank_21"]

    # 1 if the stock beat the median peer over that month, 0 if not, 0.5 on a tie (SPY)
    win = pd.Series(0.5, index=bars.index)
    win[rank > 0.5] = 1.0
    win[rank < 0.5] = 0.0
    win = win.where(rank.notna())

    # Share of winning months over up to 12 non-overlapping past months
    months = pd.concat([win.shift(21 * k) for k in range(12)], axis=1)
    count = months.notna().sum(axis=1)
    share = months.mean(axis=1).where(count >= 5)
    # Average over a month so the result does not depend on where the month boundaries fall
    share = share.rolling(21, min_periods=1).mean()

    size = (0.55 + 2.2 * (share - 0.5)).clip(0.15, 1.0).fillna(0.45)

    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.26 / vol).clip(0.35, 1.0).fillna(0.6)

    mkt = bars["mkt_close"]
    slow = mkt.rolling(200, min_periods=50).mean()
    mkt_scale = pd.Series(1.0, index=bars.index)
    mkt_scale[mkt < slow] = 0.6

    target = (size * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band: only move when the target has drifted enough, to limit costs
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target.to_numpy()):
        if abs(t - held) > 0.1:
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index)
