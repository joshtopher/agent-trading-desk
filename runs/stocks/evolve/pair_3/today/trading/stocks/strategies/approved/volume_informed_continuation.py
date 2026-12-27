import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    volume = bars["volume"].astype(float)
    ret = close.pct_change()

    vol = ret.rolling(63, min_periods=21).std()
    # today's move in units of the volatility known before today
    z = (ret / vol.shift(1)).clip(-4, 4)

    # how unusual today's volume is against the stock's own recent norm
    typical = volume.rolling(63, min_periods=21).median().shift(1)
    surprise = np.log((volume + 1.0) / (typical + 1.0)).clip(0.0, 1.5)

    # signed heavy-volume pressure over the last week (quiet days count for nothing)
    pressure = (z * surprise).rolling(5, min_periods=5).sum()

    # the following week's return, paired only once it is fully in the past
    week = (ret.rolling(5, min_periods=5).sum() / (vol.shift(5) * np.sqrt(5))).clip(-4, 4)
    past_pressure = pressure.shift(5)

    corr = past_pressure.rolling(756, min_periods=252).corr(week)
    count = week.rolling(756, min_periods=252).count()
    # rough t-statistic with overlapping weeks, so weak habits get little weight
    habit = (corr * np.sqrt(count / 5.0)).replace([np.inf, -np.inf], np.nan)
    habit = habit.clip(-2.5, 2.5).fillna(0.0)

    forecast = np.tanh(0.5 * habit * pressure.clip(-4, 4).fillna(0.0))
    forecast = forecast.ewm(span=3, adjust=False).mean()

    size = 0.50 + 0.40 * forecast

    # lighter in wild names and in a weak market, to keep drawdowns small
    risk = (0.018 / vol).clip(upper=1.0).clip(lower=0.35).fillna(0.6)
    mkt = bars["mkt_close"].astype(float)
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    size = size * risk * np.where(weak, 0.7, 1.0)
    size = size.clip(0.0, 1.0).fillna(0.0)

    # no-trade band to limit costs
    out = np.zeros(len(size))
    held = 0.0
    for i, target in enumerate(size.to_numpy()):
        if abs(target - held) >= 0.12:
            held = target
        out[i] = held
    return pd.Series(out, index=bars.index)
