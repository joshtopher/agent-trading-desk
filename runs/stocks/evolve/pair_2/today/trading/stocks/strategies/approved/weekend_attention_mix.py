"""Weekend attention mix.

Dropped premise (shared by recent rejections): a selective price pattern or a
static tilt with little exposure earns enough after costs. This one stays
broadly invested and uses WHEN attention arrives, not price patterns.
"""
import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    index = bars.index

    # Neutral weight whenever the attention data is missing.
    tilt = pd.Series(0.5, index=index)

    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        log_views = np.log(views.where(views > 0))

        # A Monday row carries Sunday's views; other rows carry weekday views
        # (Monday's to Thursday's on Tuesday to Friday rows).
        is_monday = pd.Series(pd.DatetimeIndex(index).dayofweek == 0, index=index)
        weekend = log_views.where(is_monday)
        weekday = log_views.where(~is_monday)

        # About one quarter of weeks. Medians ignore one-off news spikes.
        mix = (weekend.rolling(65, min_periods=8).median()
               - weekday.rolling(65, min_periods=30).median())

        usual = mix.rolling(252, min_periods=126).mean()
        spread = mix.rolling(252, min_periods=126).std()
        z = ((mix - usual) / spread.where(spread > 1e-9)).clip(-3.0, 3.0)

        tilt = (0.5 - 0.35 * np.tanh(z)).fillna(0.5)

    # Smaller positions in riskier stocks.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=20).std()
    risk_scale = (0.016 / vol.where(vol > 0)).clip(upper=1.0).fillna(0.5)

    # Trim, but do not exit, when the market is below its long average.
    market = bars["mkt_close"]
    market_mean = market.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(1.0, index=index).mask(market < market_mean, 0.6)

    target = tilt * risk_scale * market_scale

    # Smooth and use coarse steps to keep turnover and costs low.
    target = target.rolling(5, min_periods=1).mean()
    target = (target * 10.0).round() / 10.0

    return target.fillna(0.0).clip(0.0, 1.0)
