"""quake_first_crowd_later: Buy when a stock's wildest day came first and its busiest day later: the jolt hit, then big slow funds traded heavily once the dust settled, showing deep demand.
Busiest first, wildest after, suggests the buyers were used up: stay out. Judged over a month and a quarter, half each."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Daily swing as a share of price; only its ranking within a window matters.
    swing = (bars["high"] - bars["low"]) / bars["close"]
    volume = bars["volume"].astype(float)

    position = pd.Series(0.0, index=bars.index)
    # One month and one quarter each cast half a vote.
    for window in (21, 63):
        wildest = swing.rolling(window).apply(np.argmax, raw=True)
        busiest = volume.rolling(window).apply(np.argmax, raw=True)
        # Long only if the wildest day strictly preceded the busiest day.
        # Same day, or not enough history (NaN), counts as no.
        position += 0.5 * (wildest < busiest).astype(float)

    return position.clip(0.0, 1.0)
