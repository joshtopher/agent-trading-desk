import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: a narrow, occasional entry with mostly idle capital
    # can earn enough after costs. Here a core position is always held.
    close = bars["close"]
    prev_close = close.shift(1)

    # Daily volatility of the stock, from past closes only.
    vol = close.pct_change().rolling(60, min_periods=20).std()

    # The part of the last week's move made between close and next open.
    gap = bars["open"] / prev_close - 1.0
    gap_week = gap.rolling(5, min_periods=5).sum()
    gap_score = gap_week / (vol * np.sqrt(5.0))

    # An unusually weak week of gaps keeps the add-on for ten days.
    weak = (gap_score < -0.8).astype(float)
    reload_on = weak.rolling(10, min_periods=1).max()

    exposure = 0.45 + 0.45 * reload_on

    # Smaller positions in more volatile names.
    size = (0.018 / vol).clip(lower=0.35, upper=1.1)

    # A market-wide brake to limit drawdowns in long declines.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    brake = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (exposure * size * brake).clip(lower=0.0, upper=1.0)

    # Coarse steps avoid paying costs on tiny resizes.
    target = (target * 8.0).round() / 8.0

    return target.fillna(0.0)
