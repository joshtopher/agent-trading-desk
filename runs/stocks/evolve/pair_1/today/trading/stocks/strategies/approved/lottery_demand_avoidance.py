import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested by default and earn the difference by avoiding
    # overpriced lottery-like behaviour, not by timing short entry windows.
    close = bars["close"]
    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].pct_change()

    # Lottery demand: average of the 5 largest daily gains in the past month,
    # measured in units of the market's typical daily move.
    top_days = ret.rolling(21, min_periods=21).apply(
        lambda x: np.sort(x)[-5:].mean(), raw=True
    )
    mkt_vol = mkt_ret.rolling(126, min_periods=63).std()
    lottery = top_days / mkt_vol.replace(0.0, np.nan)
    dullness = ((4.5 - lottery) / 2.5).clip(0.0, 1.0)

    # Leverage-constrained buyers also bid up high-beta names.
    cov = ret.rolling(252, min_periods=126).cov(mkt_ret)
    var = mkt_ret.rolling(252, min_periods=126).var()
    beta = cov / var.replace(0.0, np.nan)
    beta_weight = (1.5 - 0.55 * beta).clip(0.25, 1.0)

    target = (dullness * beta_weight).fillna(0.0)

    # Smooth, then move in coarse steps to keep turnover and costs low.
    smooth = target.ewm(span=10, adjust=False).mean()
    position = (smooth * 5.0).round() / 5.0

    return position.clip(0.0, 1.0).fillna(0.0)
