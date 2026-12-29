import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: slow absorption of company-specific news, measured in an OLD window
    # (roughly months 7-12 back). No market-state or risk-off switch.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Trailing one-year beta, used to strip out the market's part of each return.
    beta = ret.rolling(252, min_periods=126).cov(mkt) / mkt.rolling(252, min_periods=126).var()
    resid = ret - beta.shift(1) * mkt

    # Residual return from 252 to 126 days ago, as a t-statistic-like score.
    old = resid.shift(126)
    total = old.rolling(126, min_periods=100).sum()
    noise = old.rolling(126, min_periods=100).std()
    noise = noise.where(noise > 1e-6)  # SPY has no residual of its own
    score = total / (noise * np.sqrt(126))

    # Scale in with the strength of the evidence; clearly negative scores are flat.
    conviction = (0.4 + 0.8 * score).clip(0.0, 1.0)

    # A slow, one-year risk budget so wild names do not dominate the account.
    # This sizes each name; it is not a timing signal.
    vol = ret.rolling(252, min_periods=126).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)

    target = (conviction * size).fillna(0.0)

    # Review once a month, on the first bar of each new month (known at that close).
    month = pd.Series(bars.index.month, index=bars.index)
    review = month != month.shift(1)
    position = target.where(review).ffill().fillna(0.0)

    # Coarse steps avoid paying costs for tiny changes.
    position = (position * 10).round() / 10
    return position.clip(0.0, 1.0)
