import math

import numpy as np
import pandas as pd

YEAR = 252          # trading days in a year
AHEAD = 21          # length of the coming stretch being forecast
MAX_YEARS = 5       # how many past years to average
TARGET_VOL = 0.25   # annualised volatility at which a position is full size


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float)

    ret = np.log(close).diff()
    excess = ret - np.log(market).diff()

    # For each past year k, the stock's market-beating return over the 21 days
    # that followed this same point in the year. The shift is always positive
    # (252k - 21), so only rows up to today are used.
    block = excess.rolling(AHEAD, min_periods=AHEAD).sum()
    past = pd.concat(
        [block.shift(YEAR * k - AHEAD) for k in range(1, MAX_YEARS + 1)],
        axis=1,
    )
    count = past.count(axis=1)
    average = past.mean(axis=1)

    # Express the average in units of its own noise, so that wild stocks and
    # short histories do not get extreme weights.
    noise = excess.rolling(YEAR, min_periods=63).std() * math.sqrt(AHEAD)
    noise = noise.where(noise > 1e-8)
    score = average / noise * np.sqrt(count)

    # Half weight means no opinion (no history yet, or SPY against itself).
    weight = (0.5 + 0.6 * score).clip(0.0, 1.0).fillna(0.5)

    # Size for the stock's own risk.
    vol = ret.rolling(42, min_periods=21).std() * math.sqrt(YEAR)
    size = (TARGET_VOL / vol.where(vol > 1e-8)).clip(upper=1.0)

    position = (weight * size).rolling(5, min_periods=1).mean()
    # Quarter steps keep small wobbles from turning into trading costs.
    position = (position * 4.0).round() / 4.0

    return position.fillna(0.0).clip(0.0, 1.0)
