import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Daily volatility, used both to judge the depth of a dip and to size it
    vol = ret.rolling(60, min_periods=20).std()

    # Depth of the 4-day move in units of the stock's own volatility
    # (volatility measured before the move, so the dip does not dilute itself)
    move = close.pct_change(4) / (vol.shift(4) * 2.0)

    # Quality filter: long uptrend, or a leader against other stocks
    long_avg = close.rolling(150, min_periods=60).mean()
    uptrend = (close > long_avg) & (long_avg > long_avg.shift(20))
    leader = (bars["xs_rank_126"] > 0.65) & (close > long_avg * 0.95)
    healthy = uptrend | leader

    # A dip that is deep enough to matter but not a collapse
    dip = (move < -0.9) & (move > -3.5)
    one_day_crash = ret < -4.0 * vol.shift(1)
    entry = (healthy & dip & ~one_day_crash).fillna(False).to_numpy()

    short_avg = close.rolling(5, min_periods=5).mean()
    bounced = (close > short_avg).fillna(False).to_numpy()

    # Smaller positions for volatile stocks
    size = (0.020 / vol).clip(lower=0.2, upper=1.0).fillna(0.0).to_numpy()

    # Halve exposure when the market is below its long average
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    regime = np.where((mkt < mkt_avg).to_numpy(), 0.5, 1.0)

    price = close.to_numpy(dtype=float)
    daily_vol = vol.fillna(0.0).to_numpy()
    out = np.zeros(len(bars))
    held = False
    days = 0
    entry_price = 0.0
    position = 0.0

    for i in range(len(bars)):
        if held:
            days += 1
            stop = price[i] < entry_price * (1.0 - 4.0 * daily_vol[i])
            if bounced[i] or days >= 10 or stop:
                held = False
                position = 0.0
        elif entry[i]:
            held = True
            days = 0
            entry_price = price[i]
            position = size[i] * regime[i]
        out[i] = position

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
