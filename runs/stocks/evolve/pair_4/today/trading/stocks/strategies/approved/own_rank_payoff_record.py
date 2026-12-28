import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    horizon = 21

    # Today's standing among peers, blended over two horizons and centred on zero.
    rank = (bars["xs_rank_63"] + bars["xs_rank_126"]) / 2.0 - 0.5

    # Record: did the standing held 21 days ago lead to beating the market since?
    # Both sides are fully known today.
    past_rank = rank.shift(horizon)
    excess = close.pct_change(horizon) - mkt.pct_change(horizon)
    excess = excess.clip(-0.3, 0.3)
    payoff = past_rank * excess

    window = payoff.rolling(504, min_periods=252)
    mean = window.mean()
    std = window.std()
    count = window.count()
    # Overlapping 21-day outcomes: far fewer independent observations than days.
    t_stat = mean / (std / np.sqrt(count / horizon))
    t_stat = t_stat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    belief = np.tanh(t_stat / 1.5)

    tilt = (belief * rank * 2.0).fillna(0.0)
    base = 0.62 + 0.38 * tilt

    # Size down stocks that are unusually volatile, so no single name dominates risk.
    vol = ret.rolling(63, min_periods=20).std()
    mvol = mret.rolling(63, min_periods=20).std()
    rel = (2.0 * mvol / vol).clip(0.45, 1.15).fillna(0.7)

    # Market throttle: slow trend and short-term turbulence.
    trend_ok = mkt > mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(trend_ok, 1.0, 0.65), index=bars.index)
    fast_vol = mret.rolling(20, min_periods=10).std() * np.sqrt(252)
    turb_scale = (0.17 / fast_vol).clip(0.4, 1.0).fillna(1.0)

    position = (base * rel).rolling(10, min_periods=1).mean()
    position = position * trend_scale * turb_scale

    # Coarse steps keep small wiggles from generating costs.
    position = (position * 10.0).round() / 10.0
    return position.clip(0.0, 1.0).fillna(0.0)
