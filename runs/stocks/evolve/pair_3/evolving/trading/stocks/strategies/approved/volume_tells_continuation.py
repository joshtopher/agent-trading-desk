"""Volume-conditioned continuation or reversal, learned per stock.

Each stock's past is used to measure whether a week's move on unusual volume
tended to carry on or give back the following week (after allowing for plain
weekly autocorrelation). The latest week is then read through that habit.
All inputs are trailing; the regression only uses completed outcome weeks.
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std()

    # Weekly move in units of the stock's own risk
    week = (close.pct_change(5) / (vol * np.sqrt(5))).clip(-3, 3)

    # Unusual volume over the week, relative to the past half year
    log_vol = np.log(bars["volume"].where(bars["volume"] > 0))
    surprise = (log_vol.rolling(5, min_periods=3).mean()
                - log_vol.rolling(126, min_periods=60).mean()).clip(-1.5, 1.5)
    inter = week * surprise

    # Regress this week's move on last week's move and its volume interaction
    y = week
    x1 = week.shift(5)
    x2 = inter.shift(5)

    def cov(a, b):
        return a.rolling(504, min_periods=250).cov(b)

    s11 = cov(x1, x1)
    s22 = cov(x2, x2)
    s12 = cov(x1, x2)
    s1y = cov(x1, y)
    s2y = cov(x2, y)
    det = (s11 * s22 - s12 * s12).where(lambda d: d > 1e-8)
    habit = (s11 * s2y - s12 * s1y) / det

    # Expected move from the volume part only, smoothed to limit churn
    forecast = (habit * inter).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    lean = np.tanh(forecast / 0.06).rolling(3, min_periods=1).mean()

    # Risk control: smaller in volatile names and in a weak market
    risk = (0.018 / vol).clip(0.35, 1.0).fillna(0.5)
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    market = pd.Series(np.where(mkt < mkt_avg, 0.5, 1.0), index=bars.index)

    target = (0.6 + 0.4 * lean) * risk * market

    # Trade only when the target has moved enough
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if np.isfinite(v) and abs(v - held) >= 0.15:
            held = v
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
