import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # How far the stock's one-month peer rank jumps from one month to the next,
    # averaged over the past year. Only the size of the jump matters, not the
    # direction or the current rank level.
    rank = bars["xs_rank_21"]
    churn = (rank - rank.shift(21)).abs().rolling(252, min_periods=84).mean()

    # Unrelated monthly ranks would give a churn near 0.33.
    stability = ((0.41 - churn) / 0.16).clip(0.0, 1.0).fillna(0.5)
    size = 0.30 + 0.70 * stability

    # Explicit risk limits, so the tilt is never the only protection.
    vol = close.pct_change().rolling(42, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.24 / vol).clip(upper=1.0).fillna(0.5)

    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_ret = mkt.pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=15).std() * np.sqrt(252)

    market_scale = pd.Series(1.0, index=bars.index)
    market_scale[mkt < mkt_avg] = 0.6
    market_scale = market_scale * (0.20 / mkt_vol).clip(lower=0.5, upper=1.0).fillna(1.0)

    target = (size * vol_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band: change the position only when the target moves enough.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.10:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
