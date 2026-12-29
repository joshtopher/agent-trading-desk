import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Intermediate-horizon cross-sectional momentum.

    Dropped premise: "hold everything by default and trim when risk shows up".
    Here the default is cash, and a stock must earn its place by having ranked
    well in the older half of the past year.
    """
    close = bars["close"]

    # Rank of the 126-day return that ended 126 days ago (about months 12 to 7).
    older = bars["xs_rank_126"].shift(126)
    # Until a year of history exists, fall back to the current six-month rank.
    rank = older.fillna(bars["xs_rank_126"])
    # A two-week average stops one noisy day from flipping membership.
    rank = rank.rolling(10, min_periods=1).mean()

    # Hysteresis: enter in the upper group, leave only once clearly below the middle.
    state = pd.Series(np.nan, index=bars.index)
    state[rank >= 0.55] = 1.0
    state[rank <= 0.40] = 0.0
    state = state.ffill().fillna(0.0)

    # Slow per-stock risk sizing.
    stock_vol = close.pct_change().rolling(63, min_periods=21).std() * np.sqrt(252)
    stock_size = (0.28 / stock_vol).clip(upper=1.0)

    # Market risk: cut when SPY is turbulent or below its long average.
    mkt = bars["mkt_close"]
    mkt_vol = mkt.pct_change().rolling(21, min_periods=15).std() * np.sqrt(252)
    calm = (0.16 / mkt_vol).clip(upper=1.0)
    above = mkt >= mkt.rolling(150, min_periods=50).mean()
    gate = pd.Series(np.where(above, 1.0, 0.5), index=bars.index)

    target = (state * stock_size * calm * gate).fillna(0.0)

    # Coarse steps keep small sizing wobbles from paying trading costs.
    target = (target * 5).round() / 5
    return target.clip(0.0, 1.0)
