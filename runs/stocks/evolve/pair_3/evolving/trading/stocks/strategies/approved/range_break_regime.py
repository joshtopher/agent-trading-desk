import numpy as np
import pandas as pd

# The last rejected ideas assumed that selective, short-lived entry timing earns
# enough after costs. This one drops that: it is invested by default, and only a
# break of the stock's own price range changes its mind.

EXIT_WINDOW = 60      # closing low that marks a breakdown
ENTRY_WINDOW = 30     # closing high that repairs it
VOL_WINDOW = 63
TARGET_VOL = 0.016    # daily volatility at which a position is full size
BROKEN_SIZE = 0.15    # fraction of normal size kept after a breakdown
MIN_CHANGE = 0.15     # ignore smaller resizing to limit turnover


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Channels use only earlier closes, so today's close can break them.
    prior = close.shift(1)
    floor = prior.rolling(EXIT_WINDOW, min_periods=EXIT_WINDOW).min()
    ceiling = prior.rolling(ENTRY_WINDOW, min_periods=ENTRY_WINDOW).max()

    breakdown = (close < floor).to_numpy()
    breakout = (close > ceiling).to_numpy()

    vol = close.pct_change().rolling(VOL_WINDOW, min_periods=20).std()
    size = (TARGET_VOL / vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = size.fillna(0.5).to_numpy()

    out = np.zeros(len(bars))
    intact = True
    held = 0.0
    for i in range(len(bars)):
        changed = False
        if intact and breakdown[i]:
            intact = False
            changed = True
        elif not intact and breakout[i]:
            intact = True
            changed = True

        target = size[i] if intact else size[i] * BROKEN_SIZE
        if changed or i == 0 or abs(target - held) >= MIN_CHANGE:
            held = target
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
