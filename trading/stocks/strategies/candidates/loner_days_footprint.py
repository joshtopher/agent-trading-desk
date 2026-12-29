"""loner_days_footprint: A fund buying slowly leaves up days side by side, while nervous sellers dump once and stop, leaving lone down days.
Once a week, hold a half position if the past quarter shows that footprint, betting the patient buyer isn't finished."""

import numpy as np
import pandas as pd

WINDOW = 63   # one quarter of trading days
EVERY = 5     # decide once a week
SIZE = 0.5    # half position


def _excess_loners(lengths):
    # Share of streaks that are a single day, minus the share expected by chance
    # for streaks with this same average length (1 / average length).
    return np.mean(lengths == 1) - len(lengths) / lengths.sum()


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].to_numpy(dtype=float)
    up = np.zeros(len(close), dtype=bool)
    up[1:] = close[1:] > close[:-1]

    position = np.zeros(len(close))
    held = 0.0
    for t in range(len(close)):
        if t >= WINDOW and t % EVERY == 0:
            w = up[t - WINDOW + 1 : t + 1]
            change = np.flatnonzero(w[1:] != w[:-1]) + 1
            held = 0.0
            if len(change) > 2:
                # only complete streaks: the first and the still-running one are dropped
                lengths = np.diff(change)
                is_up = w[change[:-1]]
                ups = lengths[is_up]
                downs = lengths[~is_up]
                if len(ups) and len(downs):
                    if _excess_loners(downs) > 0 > _excess_loners(ups):
                        held = SIZE
        position[t] = held

    return pd.Series(position, index=bars.index)
