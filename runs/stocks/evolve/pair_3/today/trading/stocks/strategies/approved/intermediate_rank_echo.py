import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Rank of the return earned from roughly 12 to 6 months ago.
    # The most recent six months are deliberately ignored.
    old_rank = bars["xs_rank_126"].shift(126)
    old_rank = old_rank.rolling(21, min_periods=1).mean().fillna(0.5)
    base = 0.20 + 0.75 * old_rank

    # Risk cap for the individual stock.
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.30 / vol).clip(0.35, 1.0).fillna(0.6)

    # Risk cap for the whole market: turbulence and long downtrend.
    mkt_vol = mkt.pct_change().rolling(21, min_periods=10).std() * np.sqrt(252)
    stress_scale = (0.17 / mkt_vol).clip(0.45, 1.0).fillna(0.8)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(mkt < mkt_avg, 0.65, 1.0), index=bars.index)

    target = (base * vol_scale * stress_scale * trend_scale).clip(0.0, 1.0)

    # No-trade band to keep costs low.
    held = 0.0
    out = []
    for value in target.to_numpy():
        if np.isfinite(value) and abs(value - held) >= 0.12:
            held = float(value)
        out.append(held)

    return pd.Series(out, index=bars.index)
