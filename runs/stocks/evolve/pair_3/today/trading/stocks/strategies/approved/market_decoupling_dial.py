import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()

    # How tightly the stock has moved with the market over the last quarter.
    corr = ret.rolling(63, min_periods=40).corr(mret)
    corr = corr.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0).round(3)

    # Where that coupling sits within the stock's own past year (0 = loosest).
    own_rank = corr.rolling(252, min_periods=63).rank(pct=True)

    loose_self = (1.0 - own_rank).fillna(0.5)
    loose_abs = ((0.75 - corr) / 0.55).clip(0.0, 1.0).fillna(0.3)

    size = 0.30 + 0.40 * loose_self + 0.30 * loose_abs

    # Keep wild names small so no single one drives the account.
    vol = ret.rolling(42, min_periods=20).std()
    risk_scale = (0.018 / vol).clip(0.25, 1.0).fillna(0.5)
    size = size * risk_scale

    # Trim when the market is below its long average.
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    size = size.where(~weak, size * 0.7)

    size = size.clip(0.0, 1.0).fillna(0.0)

    # No-trade band: move only when the target has shifted enough.
    held = 0.0
    out = np.zeros(len(size))
    for i, target in enumerate(size.to_numpy()):
        if abs(target - held) > 0.12:
            held = target
        out[i] = held

    return pd.Series(out, index=bars.index)
