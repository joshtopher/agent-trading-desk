import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that short-term dips reverse enough to pay after costs.
    # Here: slow continuation of a stock's own trend, judged by HOW it was earned.
    close = bars["close"]
    ret = close.pct_change()
    day_sign = np.sign(ret)

    # Three horizons, each skipping the latest two weeks to avoid short-term noise.
    skip = 10
    votes = []
    for h in (63, 126, 252):
        total = close.shift(skip) / close.shift(h) - 1.0
        n = h - skip
        # Up days minus down days, as a share of all days in the window.
        breadth = day_sign.shift(skip).rolling(n, min_periods=n).mean()
        up = (total > 0).astype(float)
        steady = ((total > 0) & (breadth > 0.02)).astype(float)
        vote = 0.5 * up + 0.5 * steady
        # Long horizons lack history early on; leave them out of the average.
        votes.append(vote.where(total.notna() & breadth.notna()))
    score = pd.concat(votes, axis=1).mean(axis=1)

    # Small core holding keeps diversification when few names trend.
    base = 0.15 + 0.85 * score

    # Stock risk: scale down jumpy names.
    vol = ret.rolling(63, min_periods=42).std() * np.sqrt(252)
    stock_scale = (0.28 / vol).clip(upper=1.0)

    # Market state: cut in a downtrend and when market swings are large.
    mkt = bars["mkt_close"]
    mkt_ma = mkt.rolling(150, min_periods=60).mean()
    trend_scale = pd.Series(np.where(mkt < mkt_ma, 0.55, 1.0), index=bars.index)
    mkt_vol = mkt.pct_change().rolling(21, min_periods=15).std() * np.sqrt(252)
    calm_scale = (0.20 / mkt_vol).clip(lower=0.35, upper=1.0).fillna(1.0)

    target = (base * stock_scale * trend_scale * calm_scale).fillna(0.0).clip(0.0, 1.0)

    # Trade only on meaningful changes, to keep costs low.
    held = 0.0
    out = []
    for value in target.to_numpy():
        if value == 0.0 or abs(value - held) >= 0.15:
            held = value
        out.append(held)

    return pd.Series(out, index=bars.index, dtype=float)
