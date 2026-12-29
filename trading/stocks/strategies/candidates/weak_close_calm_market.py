"""weak_close_calm_market: hold more of a stock after a week of closes near the low
of the daily range, and less when the market is turbulent."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    day_range = bars["high"] - bars["low"]

    # 0 = closed at the low, 1 = closed at the high; a flat bar counts as neutral.
    location = (close - bars["low"]) / day_range.where(day_range > 0)
    location = location.clip(0.0, 1.0).fillna(0.5)

    # The weaker the past week's closes, the larger the position.
    weakness = 1.0 - location.rolling(5).mean()

    # Scale down only when market volatility is above normal.
    mkt_vol = bars["mkt_close"].pct_change().rolling(20).std() * np.sqrt(252)
    calm = (0.15 / mkt_vol).clip(upper=1.0)

    target = (weakness * calm).fillna(0.0).clip(0.0, 1.0)

    # Trade only on a meaningful change, to keep costs down.
    held = np.zeros(len(target))
    current = 0.0
    for i, want in enumerate(target.to_numpy()):
        if abs(want - current) >= 0.2:
            current = want
        held[i] = current

    return pd.Series(held, index=bars.index)
