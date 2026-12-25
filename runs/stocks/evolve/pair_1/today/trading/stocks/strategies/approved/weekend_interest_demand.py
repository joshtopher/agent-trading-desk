import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    index = bars.index
    dow = pd.DatetimeIndex(index).dayofweek

    # Weekend-versus-weekday attention. A Monday row carries weekend views;
    # Tuesday-to-Friday rows carry views from working days.
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
    else:
        views = pd.Series(np.nan, index=index)
    log_views = np.log(views.where(views > 0))

    weekday_level = log_views.where(dow >= 1).rolling(10, min_periods=6).median()
    weekend_gap = (log_views - weekday_level).where(dow == 0)

    # About a quarter of Mondays, so one news weekend cannot dominate.
    recent = weekend_gap.rolling(65, min_periods=8).median()
    usual = recent.rolling(252, min_periods=126).mean()
    spread = recent.rolling(252, min_periods=126).std()
    score = ((recent - usual) / spread.where(spread > 1e-9)).clip(-2.0, 2.0)

    # Neutral weight when there is no attention data (early history, SPY).
    tilt = (0.6 + 0.3 * score).clip(0.15, 1.0).fillna(0.55)

    # Risk sizing: the stock's own volatility, then the market's.
    stock_vol = bars["close"].pct_change().rolling(42, min_periods=20).std() * math.sqrt(252)
    market_vol = bars["mkt_close"].pct_change().rolling(21, min_periods=15).std() * math.sqrt(252)
    stock_scale = (0.22 / stock_vol).clip(upper=1.0)
    market_scale = (0.17 / market_vol).clip(lower=0.35, upper=1.0)

    target = (tilt * stock_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # Trade only when the target has moved enough to be worth the cost.
    held = 0.0
    positions = []
    for value in target.to_numpy():
        if abs(value - held) >= 0.08 or (value == 0.0 and held > 0.0):
            held = float(value)
        positions.append(held)

    return pd.Series(positions, index=index, dtype=float)
