"""shaky_hand_on_down_days: Buy a stock when its rising days go straight from open to close but its falling days wobble back and forth, over the last three months.
Wobbly falls suggest a patient buyer keeps catching sellers, while rises meet little resistance."""

import numpy as np
import pandas as pd


def generate_signals(bars):
    # "Penmanship" of a day: share of its high-low range that became net
    # open-to-close travel. 1 = one firm stroke, 0 = all scribble.
    span = (bars["high"] - bars["low"]).replace(0, np.nan)
    body = bars["close"] - bars["open"]
    firmness = (body.abs() / span).clip(0, 1)

    window = 63  # about three months
    up_hand = firmness.where(body > 0).rolling(window, min_periods=window // 3).mean()
    down_hand = firmness.where(body < 0).rolling(window, min_periods=window // 3).mean()
    gap = up_hand - down_hand

    # Enter when rises are clearly firmer than falls; leave once they are not.
    state = pd.Series(np.nan, index=bars.index)
    state[gap > 0.05] = 1.0
    state[gap <= 0.0] = 0.0
    state = state.ffill().fillna(0.0)

    return state * 0.5
