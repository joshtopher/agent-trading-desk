import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared assumption of the recent rejects: a selective entry event earns enough
    # while mostly flat. Here the default is to be invested; channel breaks only
    # decide how much.
    close = bars["close"]

    # Channels use prior closes only (shifted), compared with today's close.
    prior = close.shift(1)
    high_63 = prior.rolling(63, min_periods=63).max()
    low_63 = prior.rolling(63, min_periods=63).min()
    high_21 = prior.rolling(21, min_periods=21).max()

    up_major = (close > high_63).to_numpy()
    down_major = (close < low_63).to_numpy()
    up_minor = (close > high_21).to_numpy()

    level = np.empty(len(close))
    state = 0.7  # neutral until the first break
    for i in range(len(close)):
        if down_major[i]:
            state = 0.15
        elif up_major[i]:
            state = 1.0
        elif up_minor[i] and state < 0.6:
            state = 0.6  # partial rebuild after a breakdown
        level[i] = state

    # Volatility sizing: calmer names get more, wild names less.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=21).std() * np.sqrt(252)
    scale = (0.25 / vol.replace(0.0, np.nan)).clip(lower=0.3, upper=1.0)

    # Hold the size steady unless it moves materially, to limit turnover.
    raw = scale.to_numpy()
    held = np.zeros(len(close))
    current = np.nan
    for i in range(len(close)):
        if not np.isnan(raw[i]):
            if np.isnan(current) or abs(raw[i] - current) > 0.15:
                current = raw[i]
        held[i] = 0.0 if np.isnan(current) else current

    position = pd.Series(level * held, index=bars.index)
    return position.fillna(0.0).clip(0.0, 1.0)
