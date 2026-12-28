import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: that a recent price move times a profitable entry.
    # Only the older half of the past year decides which stocks get more weight.
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Rank of the return from about 12 months ago to 6 months ago.
    old_rank = bars["xs_rank_126"].shift(126)
    old_rank = old_rank.rolling(21, min_periods=1).mean().fillna(0.5)
    tilt = 0.30 + 0.70 * ((old_rank - 0.20) / 0.60).clip(0.0, 1.0)

    # Market risk: smaller positions when SPY is volatile or in a long downtrend.
    mkt_ret = mkt.pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=10).std() * np.sqrt(252)
    mkt_scale = (0.14 / mkt_vol).clip(0.35, 1.0).fillna(0.7)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(mkt < mkt_avg, 0.7, 1.0), index=bars.index)

    # Stock risk: keep very volatile names from dominating the account.
    vol = close.pct_change().rolling(63, min_periods=21).std() * np.sqrt(252)
    stock_scale = (0.35 / vol).clip(0.5, 1.0).fillna(0.7)

    raw = (tilt * mkt_scale * trend_scale * stock_scale).clip(0.0, 1.0)

    # Move only when the target changes materially, to hold down costs.
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, target in enumerate(values):
        if np.isfinite(target) and abs(target - held) >= 0.15:
            held = float(target)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
