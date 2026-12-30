"""busiest_day_after_wildest: Hold a half position when the past month's busiest trading day came after its wildest price-swing day, else hold nothing.
Big funds wait for a violent day to pass before trading in bulk, so a later crowd suggests the argument over price is being settled."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    window = 21  # about one month of trading days
    size = 0.5   # half position

    prev_close = bars["close"].shift(1)
    top = np.maximum(bars["high"], prev_close)
    bottom = np.minimum(bars["low"], prev_close)
    swing = (top - bottom) / prev_close

    # Position (0 = oldest) of each record inside the trailing window.
    wildest_at = swing.rolling(window).apply(np.argmax, raw=True)
    busiest_at = bars["volume"].rolling(window).apply(np.argmax, raw=True)

    # Only the order matters. NaN during warm-up compares as False (flat).
    crowd_came_later = busiest_at > wildest_at

    return pd.Series(np.where(crowd_came_later, size, 0.0), index=bars.index)
