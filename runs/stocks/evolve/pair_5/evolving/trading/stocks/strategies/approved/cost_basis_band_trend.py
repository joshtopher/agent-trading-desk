import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Trend following around the holders' volume-weighted cost basis.

    A stock is held after it closes clearly above the average price paid over
    the past half year, and dropped after it closes clearly below it.
    Every input is a trailing window, so no future rows are used.
    """
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).clip(lower=0)

    # Volume-weighted average price paid over about six months
    traded_value = (typical * volume).rolling(126).sum()
    traded_volume = volume.rolling(126).sum()
    basis = traded_value / traded_volume.replace(0, np.nan)

    daily_vol = close.pct_change().rolling(63).std().replace(0, np.nan)

    # Distance from the cost basis in units of the stock's own weekly noise
    gap = (close / basis - 1.0) / (daily_vol * np.sqrt(5))

    # One noise unit either side of the basis; in between, keep the last state
    state = pd.Series(np.nan, index=bars.index)
    state[gap > 1] = 1.0
    state[gap < -1] = 0.0
    state[gap.isna()] = 0.0
    state = state.ffill().fillna(0.0)

    # Smaller positions in more volatile stocks, in coarse steps to save costs
    size = (0.25 / (daily_vol * np.sqrt(252))).clip(upper=1.0)
    size = (size * 5).round() / 5

    return (state * size).fillna(0.0).clip(0.0, 1.0)
