"""laggard_to_leader_rank_surge: A 6-month laggard that jumps into the top fifth of 1-month returns may be starting a re-rating that investors are slow to accept.
Buy the fresh rank surge, hold up to 20 days, leave if 1-month rank falls below the median; size down volatile names."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    r21 = bars["xs_rank_21"]
    r126 = bars["xs_rank_126"]

    # Fresh move into the top fifth of 1-month returns by a 6-month laggard.
    surge = (r21 >= 0.8) & (r21.shift(1) < 0.8) & (r126 <= 0.4)

    # Smaller positions in more volatile stocks (2% daily vol = full size).
    vol = close.pct_change().rolling(60).std()
    size = (0.02 / vol).clip(upper=1.0)

    surge_v = surge.to_numpy()
    r21_v = r21.to_numpy()
    size_v = size.to_numpy()
    out = np.zeros(len(bars))

    held = 0
    position = 0.0
    for i in range(len(bars)):
        if position > 0:
            held += 1
            if held >= 20 or r21_v[i] < 0.5:
                position = 0.0
        elif surge_v[i] and not np.isnan(size_v[i]):
            position = float(size_v[i])
            held = 0
        out[i] = position

    return pd.Series(out, index=bars.index)
