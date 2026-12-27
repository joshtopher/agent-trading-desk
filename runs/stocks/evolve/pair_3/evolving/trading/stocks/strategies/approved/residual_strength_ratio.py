import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: every stock deserves the same hold, trimmed only for risk.
    # Here the stock's market-adjusted record decides how much of it to own.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Trailing beta, shrunk toward 1 to limit estimation noise.
    cov = ret.rolling(252, min_periods=126).cov(mkt)
    var = mkt.rolling(252, min_periods=126).var()
    beta = 0.7 * (cov / var.replace(0.0, np.nan)) + 0.3

    # Each day's residual uses the beta known the day before.
    resid = ret - beta.shift(1) * mkt

    # Consistency of residual gains: about 11 months, skipping the latest month
    # (short-term moves tend to reverse).
    past = resid.shift(21)
    mean = past.rolling(231, min_periods=105).mean()
    std = past.rolling(231, min_periods=105).std()
    count = past.rolling(231, min_periods=105).count()
    score = mean / std.where(std > 1e-5) * np.sqrt(count)

    # Smooth so names near a boundary do not flip back and forth.
    score = score.ewm(span=15, adjust=False, ignore_na=True).mean()

    weight = pd.Series(0.55, index=bars.index)
    weight = weight.mask(score > 0.4, 0.8)
    weight = weight.mask(score > 1.0, 1.0)
    weight = weight.mask(score < -0.4, 0.3)
    weight = weight.mask(score < -1.0, 0.1)

    # Risk budget per name.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Market-wide brake in long downtrends.
    spy = bars["mkt_close"]
    slow = spy.rolling(200, min_periods=100).mean()
    brake = pd.Series(1.0, index=bars.index).mask(spy < slow, 0.6)

    target = weight * size.fillna(0.4) * brake

    # Coarse steps keep turnover and costs low.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
