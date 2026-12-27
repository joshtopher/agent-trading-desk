import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev = close.shift(1)

    # Split each day's return into the overnight gap and the trading session.
    overnight = np.log(bars["open"] / prev)
    intraday = np.log(close / bars["open"])
    total = np.log(close / prev)

    # How much of the past six months' move was built during the session,
    # measured in units of the stock's own noise.
    noise = total.rolling(126, min_periods=80).std() * np.sqrt(126)
    gap = (intraday.rolling(126, min_periods=80).sum()
           - overnight.rolling(126, min_periods=80).sum())
    score = (gap / noise.replace(0, np.nan)).rolling(10, min_periods=1).mean()

    tilt = pd.Series(0.65, index=bars.index)
    tilt[score > 0.3] = 0.85
    tilt[score > 1.0] = 1.0
    tilt[score < -0.5] = 0.45
    tilt[score < -1.2] = 0.3

    # Modest risk control: smaller positions in volatile names.
    vol = total.rolling(63, min_periods=20).std()
    size = (0.017 / vol).clip(upper=1.0).fillna(0.6)

    # Trim when the whole market is clearly below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    regime = pd.Series(1.0, index=bars.index)
    regime[mkt < 0.98 * mkt_avg] = 0.6

    target = (tilt * size * regime).clip(0.0, 1.0)
    target = (target * 10).round() / 10

    # Rebalance on Fridays only, to keep costs low.
    friday = pd.Series(pd.DatetimeIndex(bars.index).dayofweek == 4, index=bars.index)
    if len(friday):
        friday.iloc[0] = True
    return target.where(friday).ffill().fillna(0.0)
