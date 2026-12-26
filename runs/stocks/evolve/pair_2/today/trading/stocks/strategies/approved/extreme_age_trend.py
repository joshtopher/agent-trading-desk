import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared assumption of the last rejects: a narrow or small position still earns
    # enough. Here the book stays broadly invested and only tilts.
    close = bars["close"]
    window = 126

    # Days since the most recent window high / low (0 = today). Past data only.
    since_high = close.rolling(window, min_periods=63).apply(
        lambda w: np.argmax(w[::-1]), raw=True
    )
    since_low = close.rolling(window, min_periods=63).apply(
        lambda w: np.argmin(w[::-1]), raw=True
    )

    # +1: high is brand new and low is old; -1: the reverse.
    age_gap = ((since_low - since_high) / (window - 1)).clip(-1.0, 1.0)
    age_gap = age_gap.ewm(span=10, adjust=False).mean().fillna(0.0)

    core = (0.6 + 0.45 * age_gap).clip(0.15, 1.0)

    # Size by the stock's own risk.
    vol = close.pct_change().rolling(63, min_periods=21).std() * np.sqrt(252)
    size = (0.28 / vol).clip(0.3, 1.0).fillna(0.5)

    # Trim when the market is below its long average.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    target = (core * size * market).clip(0.0, 1.0)
    # Coarse steps avoid paying costs for tiny changes.
    target = (target * 10).round() / 10
    return target.fillna(0.0)
