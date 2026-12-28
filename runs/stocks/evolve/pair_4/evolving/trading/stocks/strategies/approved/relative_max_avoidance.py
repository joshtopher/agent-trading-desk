import numpy as np
import pandas as pd

# Premise: lottery-like payoffs are overpriced (the "MAX effect").
# "Lottery-like" is relative: a stock's largest recent up days are compared with
# the market's over the same window, so a market-wide rise in volatility does
# not by itself push the whole book to cash.

WINDOW = 21       # about one month of daily returns
TOP_DAYS = 5      # average of the best days, steadier than the single maximum
LIMIT = 3.0       # best days this many times the market's or more: not held
MAX_WEIGHT = 0.7  # keeps the whole account partly in cash
STEP = 0.2        # position grid, so small changes do not trade


def _best_days(close: pd.Series) -> pd.Series:
    """Mean of the TOP_DAYS largest returns in the trailing window."""
    return close.pct_change().rolling(WINDOW).apply(
        lambda x: np.sort(x)[-TOP_DAYS:].mean(), raw=True
    )


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    stock_best = _best_days(bars["close"])
    market_best = _best_days(bars["mkt_close"])

    # 1 = as lottery-like as the market; the ratio is undefined if the market
    # had no positive best days, and the position is then flat.
    ratio = stock_best / market_best.where(market_best > 0)

    # Full weight at the market's level or below, falling to zero at LIMIT.
    score = ((LIMIT - ratio) / (LIMIT - 1.0)).clip(0.0, 1.0)
    target = (MAX_WEIGHT * score / STEP).round() * STEP

    return target.fillna(0.0).clip(0.0, 1.0)
