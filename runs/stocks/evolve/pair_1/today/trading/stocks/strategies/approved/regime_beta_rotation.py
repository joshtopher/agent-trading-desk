import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejected ideas waited for a special moment (a dip, a date)
    # and sat mostly in cash. This one is always invested to some degree and
    # only changes WHICH kind of stock carries the risk.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()

    # Market health from 0 to 1: three slow, independent votes on SPY.
    above_long = (mkt > mkt.rolling(200, min_periods=100).mean()).astype(float)
    mid = mkt.rolling(50, min_periods=30).mean()
    rising = (mid > mid.shift(20)).astype(float)
    mvol = mret.rolling(21, min_periods=15).std()
    usual_vol = mvol.rolling(252, min_periods=60).median()
    calm = (mvol <= 1.15 * usual_vol).astype(float)
    health = ((above_long + rising + calm) / 3.0).ewm(span=10, adjust=False).mean()

    # The stock's sensitivity to the market over about half a year.
    cov = ret.rolling(126, min_periods=60).cov(mret)
    var = mret.rolling(126, min_periods=60).var()
    beta = (cov / var.replace(0.0, np.nan)).clip(-1.0, 3.0)

    aggressive = ((beta - 0.5) / 1.0).clip(0.0, 1.0)
    defensive = ((1.5 - beta) / 1.0).clip(0.0, 1.0)

    # Healthy market: broad core, extra weight on high beta.
    # Weak market: only the low-beta names keep meaningful size.
    risk_on = 0.45 + 0.55 * aggressive
    risk_off = 0.65 * defensive
    target = health * risk_on + (1.0 - health) * risk_off

    # Size down very volatile stocks so no single name dominates the risk.
    vol = ret.rolling(63, min_periods=40).std() * np.sqrt(252)
    scale = (0.28 / vol.replace(0.0, np.nan)).clip(0.25, 1.0)

    position = (target * scale).ewm(span=5, adjust=False).mean()

    # Coarse steps avoid paying costs on tiny adjustments.
    position = (position * 8.0).round() / 8.0

    return position.fillna(0.0).clip(0.0, 1.0)
