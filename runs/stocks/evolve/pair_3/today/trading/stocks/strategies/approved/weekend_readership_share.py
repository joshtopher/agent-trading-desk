import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index
    close = bars["close"].astype(float)

    # Weekend-versus-weekday readership. Each value is the previous day's views,
    # so a Monday bar carries Sunday's readership and Tue-Fri bars carry Mon-Thu.
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
    else:
        views = pd.Series(np.nan, index=idx)
    log_views = np.log(views.where(views > 0))
    weekday = pd.Series(pd.DatetimeIndex(idx).dayofweek, index=idx)

    weekend = log_views.where(weekday == 0).rolling(63, min_periods=7).median()
    working = log_views.where(weekday > 0).rolling(63, min_periods=30).median()
    gap = weekend - working

    # Compare with the stock's own past year, so company type does not matter.
    norm = gap.rolling(252, min_periods=84).mean()
    spread = gap.rolling(252, min_periods=84).std()
    z = (gap - norm) / spread.where(spread > 1e-6)
    tilt = np.tanh(z.clip(-3, 3)).fillna(0.0)

    size = 0.6 + 0.35 * tilt

    # Lighter in wild names.
    vol = close.pct_change().rolling(42, min_periods=15).std() * math.sqrt(252)
    vol_scale = (0.27 / vol).clip(0.35, 1.0).fillna(0.6)

    # Lighter while the market is below its long average.
    mkt = bars["mkt_close"].astype(float)
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(weak, 0.65, 1.0), index=idx)

    target = (size * vol_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band keeps turnover and costs low.
    held = 0.0
    out = []
    for value in target.to_numpy():
        if abs(value - held) >= 0.12:
            held = round(float(value), 2)
        out.append(held)

    return pd.Series(out, index=idx, dtype=float)
