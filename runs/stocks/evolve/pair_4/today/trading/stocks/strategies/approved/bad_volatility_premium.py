import numpy as np
import pandas as pd


def _balance(close):
    # (upside variance - downside variance) / total variance over about a year, in [-1, 1]
    ret = close.pct_change()
    # limit single extreme days so one event does not decide a whole year
    scale = ret.rolling(252, min_periods=126).std()
    ret = ret.clip(lower=-4 * scale, upper=4 * scale)
    sq = ret ** 2
    up = sq.where(ret > 0, 0.0).where(ret.notna())
    total = sq.rolling(252, min_periods=126).sum()
    good = up.rolling(252, min_periods=126).sum()
    return (2 * good - total) / total.replace(0, np.nan)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # positive = the stock's risk leans to the upside more than the market's does
    lean = _balance(close) - _balance(mkt)
    tilt = (0.65 - 3.0 * lean).clip(0.2, 1.0).fillna(0.6)

    # market stress: trim when recent market volatility is high against its own year
    mret = mkt.pct_change()
    fast = mret.rolling(21, min_periods=15).std()
    slow = mret.rolling(252, min_periods=126).std()
    calm = (slow / fast).clip(0.4, 1.0).fillna(0.8)

    trend = mkt.rolling(200, min_periods=100).mean()
    weak = pd.Series(np.where(mkt < trend, 0.75, 1.0), index=bars.index)

    target = (tilt * calm * weak).rolling(5, min_periods=1).mean()

    # step band: only move when the target drifts well away from the current holding
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if np.isfinite(v) and abs(v - held) >= 0.12:
            held = float(v)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
