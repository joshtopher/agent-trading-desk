"""Relative-strength line leading price.

Premise: continuation, not rebound. A stock/SPY ratio making a six-month high
while the stock's own price has not yet done so marks demand that is hidden by
a soft market. Hold more of such stocks for about two months, as long as the
ratio has not broken down.
"""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ratio = close / mkt

    # The ratio is at a 126-day high but the price is still below its own.
    ratio_high = ratio >= ratio.rolling(126, min_periods=126).max()
    price_short = close < 0.99 * close.rolling(126, min_periods=126).max()
    lead = (ratio_high & price_short).astype(float)

    recent_lead = lead.rolling(42, min_periods=1).max() > 0
    # The lead is void once the ratio drops clearly below its 50-day average.
    intact = ratio > 0.97 * ratio.rolling(50, min_periods=50).mean()
    active = (recent_lead & intact).astype(float)

    # Small diversified core plus the add-on for leaders.
    base = 0.25 + 0.65 * active

    # Smaller positions in jumpier stocks.
    vol = close.pct_change().rolling(63, min_periods=20).std()
    size = (0.016 / vol.replace(0.0, np.nan)).clip(0.35, 1.1).fillna(0.6)

    # Moderate cut when the market is below its long average.
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (base * size * regime).clip(0.0, 1.0)

    # Coarse steps keep small volatility changes from causing trades.
    target = (target * 8).round() / 8
    return target.fillna(0.0)
