"""Same-season echo: size each stock by how it did against SPY at this time in past years.

The last rejected ideas relied on short entry windows paying after costs, which left
too little money at work. This one is always invested and only changes size slowly.
"""
import numpy as np
import pandas as pd

YEAR = 252      # trading days in a year
WINDOW = 21     # length of the coming season being looked up
MAX_YEARS = 5   # how many past years are averaged, when available


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float)

    stock_ret = np.log(close).diff()
    excess = stock_ret - np.log(market).diff()

    # Total return against SPY over each trailing 21-day window.
    window_sum = excess.rolling(WINDOW, min_periods=WINDOW).sum()

    # For each past year k, the window matching days t+1 .. t+21, k years ago.
    # It ends at t + 21 - 252k, which is always in the past.
    past = pd.concat(
        [window_sum.shift(YEAR * k - WINDOW) for k in range(1, MAX_YEARS + 1)],
        axis=1,
    )
    count = past.notna().sum(axis=1)
    average = past.mean(axis=1)

    # Scale by the noise expected in an average of `count` such windows.
    excess_vol = excess.rolling(YEAR, min_periods=63).std()
    noise = excess_vol * np.sqrt(WINDOW) / np.sqrt(count.where(count > 0))
    z = (average / noise.where(noise > 1e-8)).replace([np.inf, -np.inf], np.nan)

    # No history (or SPY itself) means a neutral tilt.
    tilt = (0.55 + 0.45 * np.tanh(z.fillna(0.0))).clip(0.1, 1.0)

    # Steady risk per name.
    vol = stock_ret.rolling(63, min_periods=21).std() * np.sqrt(YEAR)
    core = (0.22 / vol.where(vol > 1e-8)).clip(upper=1.0).fillna(0.4)

    target = (core * tilt).rolling(5, min_periods=1).mean()

    # Coarse steps keep turnover and costs low.
    position = (target * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
