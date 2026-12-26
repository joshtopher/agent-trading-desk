import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = np.log(close / close.shift(1))

    # Variance ratio: variance of 5-day returns against 5x the daily variance.
    # Above 1 means moves have been compounding, below 1 means they have been reversing.
    var_1 = ret.rolling(252, min_periods=126).var()
    var_5 = ret.rolling(5).sum().rolling(252, min_periods=126).var()
    ratio = var_5 / (5.0 * var_1.replace(0.0, np.nan))

    # Weight on following the trend; the rest goes to fading the latest week.
    follow = ((ratio - 0.75) / 0.4).clip(0.0, 1.0).fillna(0.5)

    vol = ret.rolling(42, min_periods=21).std().replace(0.0, np.nan)
    month_z = ret.rolling(21).sum() / (vol * np.sqrt(21.0))
    week_z = ret.rolling(5).sum() / (vol * np.sqrt(5.0))

    trend_view = np.tanh(month_z)
    reversal_view = np.tanh(-week_z)
    tilt = follow * trend_view + (1.0 - follow) * reversal_view
    tilt = tilt.rolling(3, min_periods=1).mean().fillna(0.0)

    base = (0.55 + 0.45 * tilt).clip(0.0, 1.0)

    # Cap the risk each name can contribute.
    size = (0.018 / vol).clip(0.3, 1.0)

    # Hold less when the market is below its long average.
    market = bars["mkt_close"]
    long_avg = market.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(market < long_avg, 0.6, 1.0), index=bars.index)

    raw = (base * size * regime).fillna(0.0)

    # Trade only when the target has moved enough to be worth the cost.
    values = raw.to_numpy()
    held = np.zeros(len(values))
    position = 0.0
    for i in range(len(values)):
        target = values[i]
        if abs(target - position) >= 0.15:
            position = target
        held[i] = position

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
