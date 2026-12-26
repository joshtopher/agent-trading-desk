import numpy as np
import pandas as pd

# Premise: no price-trend filter, dip entry or market-regime timing.
# The only trigger is a stock's own unusual trading volume.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]
    dates = pd.DatetimeIndex(bars.index)

    # Top tenth of volume compared with the previous 49 days only.
    threshold = volume.rolling(49).quantile(0.9).shift(1)
    spike = volume > threshold

    # Option expiry (third Friday) lifts volume for mechanical reasons.
    expiry = (dates.dayofweek == 4) & (dates.day >= 15) & (dates.day <= 21)
    # Big index days lift volume everywhere and say nothing about this stock.
    market_quiet = bars["mkt_close"].pct_change().abs() < 0.015

    trigger = (spike & market_quiet & ~pd.Series(expiry, index=bars.index)).to_numpy()

    # Smaller positions for more volatile names; fixed at entry to limit turnover.
    vol = close.pct_change().rolling(40).std()
    size = (0.013 / vol).clip(upper=1.0).fillna(0.0).to_numpy()

    hold_days = 21
    out = np.zeros(len(bars))
    days_left = 0
    position = 0.0
    for i in range(len(bars)):
        if trigger[i]:
            if days_left == 0:
                position = size[i]
            days_left = hold_days
        if days_left > 0:
            out[i] = position
            days_left -= 1

    return pd.Series(out, index=bars.index)
