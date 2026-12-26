import numpy as np
import pandas as pd

# Premise: post-news drift. Price and volume shocks stand in for news events.
# Dropped assumption: that a selective, small-sized price pattern earns enough on
# the whole account. Here the default is to be invested; events only tilt it.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mret = mkt.pct_change()
    excess = ret - mret

    # Shock thresholds use only the days before the event day.
    usual_move = excess.rolling(60, min_periods=40).std().shift(1)
    usual_volume = volume.rolling(50, min_periods=30).median().shift(1)
    heavy = volume > 1.8 * usual_volume
    up = (heavy & (excess > 2.5 * usual_move)).to_numpy()
    down = (heavy & (excess < -2.5 * usual_move)).to_numpy()

    # Remember the latest shock for about one quarter.
    hold_days = 55
    tilt = np.full(len(bars), 0.6)
    direction = 0
    age = 0
    for i in range(len(bars)):
        if up[i]:
            direction, age = 1, 0
        elif down[i]:
            direction, age = -1, 0
        else:
            age += 1
            if age > hold_days:
                direction = 0
        if direction == 1:
            tilt[i] = 1.0
        elif direction == -1:
            tilt[i] = 0.0

    # Risk budget: smaller positions in volatile stocks and turbulent markets.
    stock_vol = ret.rolling(60, min_periods=40).std()
    stock_scale = (0.017 / stock_vol).clip(upper=1.0)

    mkt_vol = mret.rolling(20, min_periods=20).std()
    mkt_scale = (0.009 / mkt_vol).clip(lower=0.2, upper=1.0)

    mkt_trend = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(mkt < mkt_trend, 0.6, 1.0), index=bars.index)

    target = (pd.Series(tilt, index=bars.index) * stock_scale * mkt_scale * trend_scale)
    target = target.fillna(0.0).clip(0.0, 1.0).to_numpy()

    # Trade only on material changes, to keep costs low.
    out = np.zeros(len(bars))
    held = 0.0
    for i in range(len(bars)):
        want = target[i]
        if want == 0.0 or abs(want - held) >= 0.15:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
