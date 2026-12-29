import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: a change in a stock's standing among its peers matters, not the
    # market's state. Every input uses rows up to and including day t.
    rank = bars["xs_rank_63"]

    # Where the stock stands now versus where it usually stands.
    recent = rank.rolling(21, min_periods=15).mean()
    habitual = rank.rolling(252, min_periods=126).mean()
    climb = recent - habitual

    # Half a position at its usual standing, more when climbing, none when
    # it has slid well below it.
    tilt = (0.5 + 2.0 * climb).clip(0.0, 1.0)

    # Fixed risk budget per name, so wild stocks do not dominate the account.
    ret = bars["close"].pct_change()
    vol = ret.rolling(63, min_periods=42).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    target = (tilt * size).fillna(0.0)

    # Revise once a week (last Friday's value is carried forward) and in
    # coarse steps, to keep trading costs low.
    friday = pd.Series(bars.index.dayofweek == 4, index=bars.index)
    weekly = target.where(friday).ffill().fillna(0.0)
    position = (weekly * 5.0).round() / 5.0

    return position.clip(0.0, 1.0)
