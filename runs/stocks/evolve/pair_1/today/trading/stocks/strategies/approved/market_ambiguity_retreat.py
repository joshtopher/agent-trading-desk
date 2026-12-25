import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no entry timing windows. Always invested; only the size moves, slowly,
    # with how uncertain the market's risk level is (volatility of volatility),
    # which is separate from how high volatility is or where the trend points.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Instability of SPY's short-term volatility, on a log scale so the level drops out.
    mkt_vol = mkt.rolling(10, min_periods=10).std()
    log_vol = np.log(mkt_vol.clip(lower=1e-5))
    instability = log_vol.rolling(63, min_periods=40).std()

    # Where today's instability sits against its own past two years (0 calm, 1 extreme).
    ambiguity = instability.rolling(504, min_periods=126).rank(pct=True)
    ambiguity = ambiguity.fillna(0.5).rolling(10, min_periods=1).mean()

    # Stocks that move more with the market carry more of the uncertain risk.
    cov = ret.rolling(252, min_periods=63).cov(mkt)
    var = mkt.rolling(252, min_periods=63).var()
    beta = (cov / var.replace(0.0, np.nan)).fillna(1.0).clip(0.4, 1.6)

    # Slow volatility scaling of the stock's own risk.
    own_vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    base = (0.11 / own_vol.replace(0.0, np.nan)).clip(upper=0.6)

    cut = (0.65 * ambiguity * beta).clip(0.0, 0.85)
    target = (base * (1.25 - cut)).clip(0.0, 1.0)

    # Coarse steps keep turnover, and so costs, low.
    target = target.rolling(5, min_periods=1).mean()
    target = (target / 0.05).round() * 0.05
    return target.fillna(0.0).clip(0.0, 1.0)
