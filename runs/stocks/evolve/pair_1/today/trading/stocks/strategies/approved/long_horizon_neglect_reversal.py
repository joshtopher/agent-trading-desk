"""Long-horizon reversal, always invested.

The last rejected ideas sat mostly in cash and waited for short entry windows.
This one drops that: it holds a position every day, and the signal only sets
how large it is. The signal is multi-year relative performance against SPY,
skipping the latest year so that it does not simply bet against momentum.
Only past rows are used (shift with positive lags and trailing windows).
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float).ffill()

    log_close = np.log(close)
    rel = log_close - np.log(market)

    # Relative return from three years ago to one year ago.
    past = rel.shift(252) - rel.shift(756)

    # Express it in units of the stock's own relative noise over two years.
    rel_vol = rel.diff().rolling(504, min_periods=252).std().shift(252)
    score = past / (rel_vol * np.sqrt(504)).replace(0.0, np.nan)
    score = score.clip(-2.0, 2.0)

    # Laggards get more, long-run winners less. Unknown history is neutral.
    tilt = (0.6 - 0.35 * score).clip(0.15, 1.0)
    tilt = tilt.fillna(0.55)

    # Volatility-scaled size keeps drawdowns contained in turbulent periods.
    vol = log_close.diff().rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Coarse steps and light smoothing limit turnover and costs.
    target = (tilt * size).rolling(10, min_periods=1).mean()
    target = (target * 10).round() / 10

    return target.fillna(0.0).clip(0.0, 1.0)
