import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Medium-term leadership relative to the other stocks, lightly smoothed
    strength = (0.5 * bars["xs_rank_126"] + 0.5 * bars["xs_rank_63"]).rolling(5).mean()

    # Hysteresis: enter in the top 35%, stay until it drops into the bottom 55%
    state = pd.Series(np.nan, index=bars.index)
    state[strength >= 0.65] = 1.0
    state[strength < 0.45] = 0.0
    state = state.ffill().fillna(0.0)

    # Smaller positions in volatile stocks, in coarse steps to avoid daily churn
    vol = close.pct_change().rolling(42).std() * np.sqrt(252)
    size = (0.28 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    # Reduce exposure when the market is below its long trend
    mkt = bars["mkt_close"]
    mkt_ok = mkt > mkt.rolling(150).mean()
    regime = pd.Series(np.where(mkt_ok, 1.0, 0.25), index=bars.index)

    signal = state * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
