"""Hold more of a stock while it is decoupled from the market.

The last three rejected ideas were mostly flat and relied on short timing
windows to earn their return. This one stays invested all the time and only
changes size, slowly, based on how much the stock moves with SPY.
"""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Risk sizing: smaller positions in more volatile names.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Co-movement with the market over the past quarter.
    corr = ret.rolling(63, min_periods=40).corr(mkt)
    corr = corr.replace([np.inf, -np.inf], np.nan)

    # Low level of correlation, and low relative to the stock's own past year.
    level = 1.0 - corr.clip(lower=0.0, upper=1.0)
    own_rank = corr.rolling(252, min_periods=126).rank(pct=True)
    score = 0.5 * level + 0.5 * (1.0 - own_rank)

    # Neutral during warm-up, and for the market itself (correlation of one).
    score = score.fillna(0.5)
    score = score.mask(corr > 0.999, 0.5)

    target = (size * (0.3 + 1.0 * score)).fillna(0.0)

    # Smooth and step the position so that costs stay low.
    target = target.rolling(10, min_periods=1).mean()
    target = (target * 5.0).round() / 5.0

    return target.clip(lower=0.0, upper=1.0)
