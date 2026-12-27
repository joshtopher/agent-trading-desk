import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Volatility-sized core, topped up after a high-volume undercut reversal.

    Premise: the information is in how a down day ends, not in how far the
    price fell or whether a long trend is up. A stock that breaks its recent
    low, then closes high in the day's range on heavy volume, has found a
    buyer. The low of that day is the point where the idea is proven wrong.
    """
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    volume = bars["volume"]

    # Position scale from the stock's own volatility, in coarse steps so that
    # small changes in volatility do not cause trades.
    vol = close.pct_change().rolling(63, min_periods=20).std()
    scale = (0.018 / vol).clip(lower=0.4, upper=1.0)
    scale = ((scale * 5).round() / 5).fillna(0.6)

    # Reversal day: undercuts the prior 10-day low, closes in the upper part
    # of its range, on volume above what is normal for this stock.
    prior_low = low.shift(1).rolling(10, min_periods=10).min()
    normal_volume = volume.shift(1).rolling(20, min_periods=20).median()
    day_range = (high - low).replace(0, np.nan)
    close_location = (close - low) / day_range

    reversal = (
        (low < prior_low)
        & (close_location > 0.6)
        & (volume > 1.25 * normal_volume)
    )

    reversal_values = reversal.to_numpy()
    low_values = low.to_numpy()
    close_values = close.to_numpy()

    hold_days = 15
    days_left = 0
    stop_level = np.nan
    add = np.zeros(len(bars))

    for i in range(len(bars)):
        if reversal_values[i]:
            # A new reversal restarts the clock and moves the failure level.
            days_left = hold_days
            stop_level = low_values[i]
        elif days_left > 0:
            days_left -= 1
            if close_values[i] < stop_level:
                days_left = 0
        if days_left > 0:
            add[i] = 1.0

    core = 0.5
    extra = 0.5
    target = scale * (core + extra * pd.Series(add, index=bars.index))
    return target.clip(0.0, 1.0).fillna(0.0)
