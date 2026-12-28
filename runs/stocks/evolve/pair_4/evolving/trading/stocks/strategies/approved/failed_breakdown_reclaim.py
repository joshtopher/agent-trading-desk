import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    # Failed breakdown: trades under the prior 20-day low, then closes
    # in the top 40% of the day's range.
    prior_low = low.rolling(20).min().shift(1)
    day_range = (high - low).where(high > low)
    location = (close - low) / day_range
    reclaim = (low < prior_low) & (location > 0.6)

    # The add lasts 15 sessions and ends for good if a close breaks
    # the low of the reclaim day.
    floor = low.where(reclaim).ffill(limit=14)
    episode = reclaim.astype(int).cumsum()
    broken = (close < floor).astype(int).groupby(episode).cummax()
    live = floor.notna() & (broken == 0)

    base = pd.Series(0.3, index=bars.index)
    base = base + 0.5 * live.astype(float)

    # Size by the stock's own volatility, in coarse steps to limit turnover.
    returns = close.pct_change()
    vol = returns.rolling(63).std() * np.sqrt(252)
    scale = (0.25 / vol).clip(upper=1.0)
    scale = (scale * 4).round() / 4

    # Halve exposure while the whole market is turbulent.
    mkt_vol = bars["mkt_close"].pct_change().rolling(15).std() * np.sqrt(252)
    market = pd.Series(1.0, index=bars.index)
    market[mkt_vol > 0.25] = 0.5

    position = base * scale * market
    return position.fillna(0.0).clip(0.0, 1.0)
