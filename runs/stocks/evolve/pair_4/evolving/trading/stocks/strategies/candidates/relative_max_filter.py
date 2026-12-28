import numpy as np
import pandas as pd

# Premise: lottery-like payoffs are overpriced (the "MAX effect").
# "Lottery-like" is relative: a stock's largest recent up days are compared with
# the market's over the same window, so a market-wide rise in volatility does
# not by itself push the whole book to cash.
# A stock is either held or not, so small moves in the ratio do not resize it.

WINDOW = 21    # about one month of daily returns
TOP_DAYS = 5   # average of the best days, steadier than the single maximum
LIMIT = 2.0    # best days this many times the market's or more: not held
WEIGHT = 0.6   # keeps the whole account partly in cash


def _best_days(close: pd.Series) -> pd.Series:
    """Mean of the TOP_DAYS largest returns in the trailing window."""
    return close.pct_change().rolling(WINDOW).apply(
        lambda x: np.sort(x)[-TOP_DAYS:].mean(), raw=True
    )


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    stock_best = _best_days(bars["close"])
    market_best = _best_days(bars["mkt_close"])

    # Undefined if the market had no positive best days; the position is then
    # flat, as it is during the warm-up window.
    ratio = stock_best / market_best.where(market_best > 0)

    held = ratio < LIMIT  # False where the ratio is NaN
    return held.astype(float) * WEIGHT
