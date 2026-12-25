import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Market regime from which came last for SPY: a new closing high or a new closing low.

    Uses only rows up to and including each day.
    """
    mkt = bars["mkt_close"].astype(float).ffill()
    close = bars["close"].astype(float).ffill()
    position = pd.Series(np.arange(len(bars), dtype=float), index=bars.index)

    horizons = (21, 63, 126)
    score = pd.Series(0.0, index=bars.index)
    for n in horizons:
        new_high = mkt >= mkt.rolling(n, min_periods=n).max()
        new_low = mkt <= mkt.rolling(n, min_periods=n).min()
        last_high = position.where(new_high).ffill().fillna(-1.0)
        last_low = position.where(new_low).ffill().fillna(-1.0)
        score += (last_high > last_low).astype(float)
    score /= len(horizons)

    # Keep a small core in weak markets so rebounds are not missed entirely.
    exposure = 0.2 + 0.8 * score

    # Slow, coarse risk sizing per stock to avoid frequent small trades.
    vol = close.pct_change().rolling(126, min_periods=42).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = (size * 5).round() / 5
    size = size.clip(lower=0.2).fillna(0.4)

    signal = (exposure * size).clip(0.0, 1.0)
    return signal.fillna(0.0)
