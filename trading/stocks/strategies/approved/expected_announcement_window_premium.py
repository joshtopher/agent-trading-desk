"""expected_announcement_window_premium: Stocks tend to earn a premium into scheduled earnings, as uncertainty and attention rise. Infer each stock's quarterly news dates from past volume-plus-price shocks, and hold only just before the next one is due."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold a stock only when its quarterly announcement looks due.

    An announcement is proxied by a day with both unusual volume and an
    unusual move relative to SPY. A stock is held when such shocks showed up
    at this point of the cycle in at least 3 of the last 4 quarters, and the
    current quarter's shock has not happened yet.
    """
    close = bars["close"]
    volume = bars["volume"]

    excess = close.pct_change() - bars["mkt_close"].pct_change()

    # Baselines use only days before the one being judged.
    usual_volume = volume.rolling(60, min_periods=40).median().shift(1)
    usual_move = excess.rolling(60, min_periods=40).std().shift(1)

    shock = (
        (volume > 1.8 * usual_volume) & (excess.abs() > 2.0 * usual_move)
    ).astype(float)

    # For each of the past 4 quarters (about 63 sessions each), check for a
    # shock near the spot that corresponds to the next several sessions.
    # shift(s).rolling(12) covers lags s through s + 11.
    hits = pd.Series(0.0, index=bars.index)
    for quarter in range(1, 5):
        start = 63 * quarter - 9
        seen = shock.shift(start).rolling(12, min_periods=12).max()
        hits = hits + seen.fillna(0.0)

    # Once a shock has just occurred, the event is behind us: step aside.
    already_reported = shock.rolling(15, min_periods=1).max() > 0

    signal = ((hits >= 3) & ~already_reported).astype(float)
    return signal.fillna(0.0)
