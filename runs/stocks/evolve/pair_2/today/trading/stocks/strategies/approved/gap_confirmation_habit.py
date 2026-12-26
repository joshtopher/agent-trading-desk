import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev = close.shift(1)

    # Split each day into the overnight gap and the trading session.
    gap = np.log(bars["open"] / prev)
    session = np.log(close / bars["open"])
    gap = gap.replace([np.inf, -np.inf], np.nan)
    session = session.replace([np.inf, -np.inf], np.nan)

    # Clip extremes so that one report day does not decide the habit.
    gap_sd = gap.rolling(126, min_periods=63).std()
    ses_sd = session.rolling(126, min_periods=63).std()
    g = gap.clip(-3 * gap_sd, 3 * gap_sd)
    s = session.clip(-3 * ses_sd, 3 * ses_sd)

    # Habit: does the session extend (+) or undo (-) the gap, over half a year?
    habit = g.rolling(126, min_periods=63).corr(s)
    habit = habit.replace([np.inf, -np.inf], np.nan)
    habit = (habit / 0.15).clip(-1.0, 1.0)

    # Direction and size of the past month's overnight news, in own-risk units.
    recent = g.rolling(21, min_periods=21).sum() / (gap_sd * math.sqrt(21))
    recent = np.tanh(recent.replace([np.inf, -np.inf], np.nan))

    tilt = (habit * recent).fillna(0.0)

    # Volatility-sized core.
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std()
    size = (0.018 / vol).clip(0.35, 1.0).fillna(0.5)

    # Trim when the market is below its long average.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(weak, 0.65, 1.0), index=bars.index)

    target = (0.6 + 0.55 * tilt).clip(0.0, 1.0) * size * market

    # Smooth and step the position to keep trading costs down.
    target = target.ewm(span=5, adjust=False).mean()
    target = (target * 10).round() / 10

    return target.clip(0.0, 1.0).fillna(0.0)
