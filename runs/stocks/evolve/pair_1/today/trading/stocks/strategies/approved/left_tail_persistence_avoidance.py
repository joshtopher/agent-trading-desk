import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: bad tails cluster and are underpriced (left-tail momentum).
    # The position is held by default and reduced only on stock-specific damage,
    # so it does not rely on short entry windows.
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Remove the market's part, using a beta estimated only from earlier days,
    # so that market-wide selloffs do not count against a single stock.
    beta = (ret.rolling(126, min_periods=40).cov(mkt)
            / mkt.rolling(126, min_periods=40).var())
    beta = beta.shift(1).clip(0.0, 3.0).fillna(1.0)
    resid = ret - beta * mkt

    # A tail day is worse than this stock's own prior-year 5th percentile.
    threshold = resid.rolling(252, min_periods=60).quantile(0.05).shift(1)
    tail = ((resid < threshold) & (resid < -0.01)).astype(float)
    cluster = tail.rolling(42, min_periods=1).sum()

    # An extreme day is more than three of its usual daily moves to the downside.
    usual = resid.rolling(126, min_periods=40).std().shift(1)
    extreme = ((resid < -3.0 * usual) & (resid < -0.02)).astype(float)
    recent_extreme = extreme.rolling(42, min_periods=1).max()

    # About two tail days per 42 are normal; more than that scales exposure down.
    health = (1.3 - 0.2 * cluster).clip(0.15, 1.0)
    health = health * (1.0 - 0.4 * recent_extreme.fillna(0.0))

    # Plain volatility sizing to limit drawdowns.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.20 / vol).clip(0.0, 1.0)

    target = (size * health).fillna(0.0).clip(0.0, 1.0)

    # Coarse steps keep turnover and costs low.
    target = (target * 8.0).round() / 8.0
    return target.astype(float)
