"""never_said_word_premium: Each day is a letter: where it opened and closed between its low and high. When the last two letters spell a word unseen all year, buy and hold 10 days: trading programs with no precedent hold back, and whoever holds the stock meanwhile should be paid for it."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    parts = 3      # low / middle / high part of the day's range
    memory = 252   # one year of remembered words
    hold = 10      # two trading weeks

    span = (bars["high"] - bars["low"]).replace(0, np.nan)

    def place(price):
        where = ((price - bars["low"]) / span).fillna(0.5).clip(0, 1)
        return np.minimum(np.floor(where * parts), parts - 1)

    # one letter per day: where it opened and where it closed
    letter = place(bars["open"]) * parts + place(bars["close"])
    # a two-day word: yesterday's letter followed by today's
    word = (letter.shift(1) * parts * parts + letter).to_numpy()

    new_word = np.zeros(len(bars))
    for i in range(memory + 1, len(bars)):
        if word[i] not in word[i - memory:i]:
            new_word[i] = 1.0

    signal = pd.Series(new_word, index=bars.index).rolling(hold, min_periods=1).max()
    return signal.fillna(0.0).clip(0.0, 1.0)
