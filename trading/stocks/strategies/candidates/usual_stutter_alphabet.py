"""usual_stutter_alphabet: Call each day a letter by where it opened and closed between its low and high; hold while the past month repeats the same few letters more than is usual for this stock.
A big fund's computer filling a huge order the same way daily may leave this stutter, and be paid for."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    span = bars["high"] - bars["low"]
    span = span.where(span > 0)

    # Each day becomes one of 9 letters: thirds of the range for open and close.
    open_third = np.floor(3 * (bars["open"] - bars["low"]) / span).clip(0, 2)
    close_third = np.floor(3 * (bars["close"] - bars["low"]) / span).clip(0, 2)
    letter = 3 * open_third + close_third

    # Chance that two days from the past month carry the same letter.
    repetition = pd.Series(0.0, index=bars.index)
    for code in range(9):
        share = (letter == code).astype(float).rolling(21).mean()
        repetition = repetition + share ** 2

    # A stutter is repetition above the stock's own past-year average.
    usual = repetition.rolling(252).mean()
    return (repetition > usual).astype(float)
