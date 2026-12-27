import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std()

    # Open-to-close move in units of the stock's own prior daily noise
    session = np.log(close / bars["open"])
    z = (session / vol.shift(1).replace(0, np.nan)).clip(-3, 3)

    # The weekday of day t is known on day t (no peeking at the next date)
    is_friday = pd.Series(pd.DatetimeIndex(bars.index).dayofweek == 4, index=bars.index)
    fri = z.where(is_friday)
    other = z.where(~is_friday)

    f = fri.rolling(252, min_periods=30)
    o = other.rolling(252, min_periods=120)
    spread = f.mean() - o.mean()
    err = np.sqrt(f.var() / f.count() + o.var() / o.count())
    t_stat = spread / err.replace(0, np.nan)

    score = np.tanh(t_stat).fillna(0.0)
    size = 0.55 + 0.4 * score

    # Lighter in wild names
    ann_vol = vol * np.sqrt(252)
    vol_scale = (0.28 / ann_vol.replace(0, np.nan)).clip(0.35, 1.0).fillna(0.6)

    # Lighter when the market is below its long average
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(weak, 0.65, 1.0), index=bars.index)

    target = (size * vol_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs
    out = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target.to_numpy()):
        if abs(want - held) > 0.12:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
