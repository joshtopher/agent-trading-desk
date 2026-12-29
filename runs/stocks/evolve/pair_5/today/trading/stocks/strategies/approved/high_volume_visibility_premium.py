import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """High-volume return premium, measured against each stock's own recent weeks.

    Price direction, trend and market state are deliberately not used to decide
    what to hold. Every input is a trailing window, so day t uses data up to t.
    """
    volume = bars["volume"].astype(float)
    close = bars["close"].astype(float)

    # Average share volume over the latest week (rolling 5 trading days).
    week = volume.rolling(5).mean()

    # Share of the previous 10 non-overlapping weeks that this week out-traded.
    beaten = pd.Series(0.0, index=bars.index)
    for k in range(1, 11):
        beaten += (week > week.shift(5 * k)).astype(float)
    busy = (beaten / 10.0).where(week.shift(50).notna())

    # Quiet weeks map to 0, busy weeks to 1.
    visibility = ((busy - 0.2) / 0.6).clip(0.0, 1.0)

    # New buyers arrive gradually: carry each burst for about a month.
    carried = visibility.rolling(21).mean()

    # Simple risk budget so very wild names take less of the account.
    daily_vol = close.pct_change().rolling(63).std()
    size = (0.02 / daily_vol).clip(upper=1.0)

    target = carried * size

    # Move in steps of 0.2 to avoid paying costs on tiny changes.
    target = (target * 5.0).round() / 5.0

    return target.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)
