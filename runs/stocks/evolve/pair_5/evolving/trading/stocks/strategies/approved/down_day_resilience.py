import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()
    excess = ret - mret

    # Strength measured only on days the market fell (past 126 days).
    down = (mret < 0).astype(float)
    n_down = down.rolling(126, min_periods=63).sum()
    down_mean = (excess * down).rolling(126, min_periods=63).sum() / n_down
    ex_std = excess.rolling(126, min_periods=63).std()
    resilience = down_mean / ex_std.replace(0.0, np.nan)

    # Overall relative return, so that merely defensive laggards are not favoured.
    overall = excess.rolling(126, min_periods=63).mean() / ex_std.replace(0.0, np.nan)

    res_score = (resilience / 0.25).clip(-1.0, 1.0).fillna(0.0)
    all_score = (overall / 0.08).clip(-1.0, 1.0).fillna(0.0)
    weight = (0.40 + 0.35 * res_score + 0.30 * all_score).clip(0.0, 1.0)

    # Risk sizing: the stock's own volatility and market turbulence.
    own_vol = ret.rolling(63, min_periods=20).std()
    own_scale = (0.018 / own_vol).clip(upper=1.0).fillna(0.5)

    mkt_vol = mret.rolling(21, min_periods=10).std()
    mkt_scale = (0.010 / mkt_vol).clip(lower=0.35, upper=1.0).fillna(0.7)

    long_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < long_avg, 0.7, 1.0), index=bars.index)

    slow = (weight * own_scale).rolling(10, min_periods=1).mean()
    target = slow * mkt_scale * regime

    # Coarse steps keep turnover and costs low.
    target = (target * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
