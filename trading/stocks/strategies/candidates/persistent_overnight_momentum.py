"""persistent_overnight_momentum: A stock's steady overnight (close-to-open) gains reflect recurring demand that tends to persist, unlike its intraday moves.
Hold names with a strong one-year overnight record, reviewed monthly; size down when volatile and stand aside when SPY is below its 200d SMA."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Overnight return, clipped so a few earnings gaps cannot make the record.
    overnight = (bars["open"] / close.shift(1) - 1.0).clip(-0.03, 0.03)

    # Annualised mean / std of the past year's overnight returns (consistency).
    mean = overnight.rolling(252, min_periods=231).mean()
    std = overnight.rolling(252, min_periods=231).std()
    score = mean / std.replace(0.0, np.nan) * np.sqrt(252)

    # Review only on the first trading day of each month (known on that day).
    dates = pd.DatetimeIndex(bars.index)
    month = pd.Series(dates.year * 12 + dates.month, index=bars.index)
    review = month != month.shift(1)

    # Hysteresis: enter on a strong record, leave only once it fades.
    state = pd.Series(np.nan, index=bars.index)
    state[review & (score > 0.8)] = 1.0
    state[review & (score < 0.3)] = 0.0
    state = state.ffill().fillna(0.0)

    # Smaller positions in volatile names, also set at the monthly review.
    vol = close.pct_change().rolling(63).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = size.where(review).ffill().fillna(0.0)

    # Market filter with a 1% band to limit whipsaw.
    mkt = bars["mkt_close"]
    sma = mkt.rolling(200).mean()
    regime = pd.Series(np.nan, index=bars.index)
    regime[mkt > sma * 1.01] = 1.0
    regime[mkt < sma * 0.99] = 0.0
    regime = regime.ffill().fillna(0.0)

    signal = state * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
