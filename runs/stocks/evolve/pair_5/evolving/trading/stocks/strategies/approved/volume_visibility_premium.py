"""High-volume visibility premium.

Premise: a stock's abnormal trading volume (against its own recent history) changes how
many investors notice it. Heavy days are followed by drift up, quiet days by lagging.
The strategy stays invested by default and tilts, instead of waiting in cash for a rare
trigger. Every calculation uses only the current and earlier rows.
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]
    ret = close.pct_change()
    dates = pd.DatetimeIndex(bars.index)
    month = np.asarray(dates.month)
    day = np.asarray(dates.day)
    weekday = np.asarray(dates.dayofweek)

    # Volume that is high or low only because of the calendar says nothing about the stock.
    expiry = (weekday == 4) & (day >= 15) & (day <= 21)
    holiday_lull = (
        ((month == 12) & (day >= 22))
        | ((month == 11) & (weekday == 4) & (day >= 23))
        | ((month == 7) & (day <= 5))
    )

    vol_rank = volume.rolling(50, min_periods=50).rank(pct=True)

    # A heavy day that is also a crash is bad news, not fresh visibility.
    usual_move = ret.rolling(63, min_periods=42).std().shift(1)
    crash = ret < -2.5 * usual_move

    heavy = ((vol_rank >= 0.9) & ~crash & ~pd.Series(expiry, index=bars.index)).astype(float)
    quiet = ((vol_rank <= 0.1) & ~pd.Series(holiday_lull, index=bars.index)).astype(float)

    balance = heavy.rolling(20, min_periods=1).sum() - quiet.rolling(20, min_periods=1).sum()
    tilt = (balance / 3.0).clip(-1.0, 1.0)
    base = 0.6 + 0.4 * tilt

    # Modest risk sizing so turbulent periods do not dominate the drawdown.
    mkt_vol = bars["mkt_close"].pct_change().rolling(21, min_periods=15).std() * np.sqrt(252)
    own_vol = ret.rolling(63, min_periods=42).std() * np.sqrt(252)
    mkt_scale = (0.16 / mkt_vol).clip(0.35, 1.0)
    own_scale = (0.35 / own_vol).clip(0.5, 1.0)

    target = (base * mkt_scale * own_scale).clip(0.0, 1.0).fillna(0.0)

    # Trade only on meaningful changes to keep costs low.
    held = 0.0
    out = np.zeros(len(target))
    for i, want in enumerate(target.to_numpy()):
        if abs(want - held) >= 0.2 or want == 0.0:
            held = round(float(want) * 10) / 10
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
