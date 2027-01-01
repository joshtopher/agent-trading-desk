"""flat_price_volume_shock_premium: A burst of volume with almost no price move raises a stock's visibility and draws new buyers over later weeks (high-volume return premium).
Unlike recent ideas, it assumes no price continuation or dip bounce: buy such days in any trend and hold 10 sessions."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]
    ret = close.pct_change()

    # Today's volume ranks in the top tenth of the last 50 sessions (today included).
    volume_shock = volume.rolling(50).rank(pct=True) > 0.9

    # The price barely moved: less than half of a typical daily move,
    # measured on the 60 sessions before today.
    typical_move = ret.rolling(60).std().shift(1)
    flat_price = ret.abs() < 0.5 * typical_move

    entry = (volume_shock & flat_price).astype(float)

    # Hold for 10 sessions; a new shock restarts the clock.
    position = entry.rolling(10, min_periods=1).max()
    return position.fillna(0.0).clip(0.0, 1.0)
