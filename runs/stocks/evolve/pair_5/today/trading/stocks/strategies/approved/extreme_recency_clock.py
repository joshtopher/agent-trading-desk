import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    window = 126

    # Days elapsed since the highest high and the lowest low in the trailing window.
    since_high = bars["high"].rolling(window).apply(
        lambda x: len(x) - 1 - np.argmax(x), raw=True
    )
    since_low = bars["low"].rolling(window).apply(
        lambda x: len(x) - 1 - np.argmin(x), raw=True
    )

    # +1: high set today and low at the far end of the window; -1: the reverse.
    clock = (since_low - since_high) / (window - 1)
    size = (0.5 + clock).clip(0.0, 1.0)

    # Trim names whose daily swings are large, to limit account drawdown.
    vol = bars["close"].pct_change().rolling(63).std()
    risk_scale = (0.018 / vol).clip(upper=1.0)

    target = (size * risk_scale).rolling(5).mean()

    # Trade in coarse steps to hold down costs.
    target = (target * 5).round() / 5
    return target.fillna(0.0).clip(0.0, 1.0)
