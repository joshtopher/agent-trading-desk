import numpy as np
import pandas as pd

# Premise: lottery-like payoffs are overpriced (the "MAX effect").
# Exposure depends only on the size of a stock's own largest recent up days.
# Dropped assumption: that a price-trend or market-timing rule on a heavily
# invested book is what controls drawdown.

WINDOW = 21       # about one month of daily returns
TOP_DAYS = 5      # average of the best days, steadier than the single maximum
QUIET = 0.015     # best days this small or smaller: full weight
LOTTERY = 0.045   # best days this large or larger: not held
MAX_WEIGHT = 0.7  # keeps the whole account partly in cash
SMOOTH = 5        # days of averaging, to limit turnover
STEP = 0.1        # position grid, so tiny changes do not trade


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    returns = bars["close"].pct_change()

    # Mean of the TOP_DAYS largest returns in the trailing window (past data only).
    best = returns.rolling(WINDOW).apply(
        lambda x: np.sort(x)[-TOP_DAYS:].mean(), raw=True
    )

    score = ((LOTTERY - best) / (LOTTERY - QUIET)).clip(0.0, 1.0)
    target = MAX_WEIGHT * score.rolling(SMOOTH).mean()
    target = (target / STEP).round() * STEP

    return target.fillna(0.0).clip(0.0, 1.0)
