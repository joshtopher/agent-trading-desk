import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Trend following on the structure of successive monthly lows.

    Family: trend_following. The last three rejected ideas all assumed that a
    calm or compressed state marks a safer or better time to own a stock.
    This one drops that premise and uses no volatility reading at all.
    Every input is a trailing window, so no future bar is used.
    """
    month = 21
    steps = 6

    low = bars["low"].astype(float)
    close = bars["close"].astype(float)

    # Lowest price of the trailing month, and whether it sits above the
    # lowest price of the month before it.
    floor = low.rolling(month, min_periods=month).min()
    prior_floor = floor.shift(month)
    rose = (floor > prior_floor).astype(float).where(prior_floor.notna())

    # Share of the last six non-overlapping monthly steps that rose.
    share = sum(rose.shift(month * k) for k in range(steps)) / steps

    # Nothing held with two or fewer rising steps, full size with five or more.
    position = ((share - 1.0 / 3.0) / 0.5).clip(0.0, 1.0)

    # A close under last month's floor breaks the staircase: halve the holding.
    broken = close < prior_floor
    position = position.where(~broken, position * 0.5)

    # Smooth and use coarse steps so that costs stay low.
    position = position.rolling(10, min_periods=1).mean()
    position = (position * 4.0).round() / 4.0

    return position.fillna(0.0).clip(0.0, 1.0)
