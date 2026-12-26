import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Time-series momentum, weighted by how continuously the move was made.

    Dropped premise: that short-lived entry timing (dips, calendar windows)
    earns enough to pay its costs. Positions here are reviewed once a month
    and meant to be held for months.
    """
    close = bars["close"]
    ret = close.pct_change()
    day_sign = np.sign(ret)

    # Skip the latest month, which tends to partly reverse.
    skip = 21
    scores = []
    for window in (126, 252):
        past = close.shift(skip) / close.shift(skip + window) - 1.0
        # Share of up days minus share of down days over the same window.
        breadth = day_sign.shift(skip).rolling(window).mean()
        steady = ((past > 0) & (breadth > 0.0)).astype(float)
        very_steady = ((past > 0) & (breadth > 0.05)).astype(float)
        score = 0.6 * steady + 0.4 * very_steady
        scores.append(score.where(past.notna() & breadth.notna()))

    # Use whichever horizons have enough history; flat if neither does.
    trend = pd.concat(scores, axis=1).mean(axis=1).fillna(0.0)

    # Equal risk per name: volatile stocks get smaller positions.
    vol = ret.rolling(63).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0).fillna(0.0)

    # Gentle market brake: momentum is fragile when the market trend is down.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    brake = pd.Series(np.where(mkt < mkt_avg, 0.4, 1.0), index=bars.index)

    target = (trend * size * brake).clip(0.0, 1.0)

    # Review only on the first session of each month (known on that day),
    # then hold unchanged until the next review.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)
    held = target.where(review).ffill().fillna(0.0)

    # Coarse steps avoid paying costs for tiny resizes.
    held = (held * 10).round() / 10
    return held.clip(0.0, 1.0)
