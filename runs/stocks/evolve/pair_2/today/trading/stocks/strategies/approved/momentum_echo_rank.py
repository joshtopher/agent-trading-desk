import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Rank of the 126-day return that ended 126 days ago (roughly months 7-12 back).
    # Averaged over a month so that one noisy start or end date matters less.
    echo = bars["xs_rank_126"].shift(126).rolling(21, min_periods=1).mean()
    echo = echo.fillna(0.5)
    tilt = ((echo - 0.30) / 0.50).clip(0.0, 1.0)

    # Per-stock risk budget, using a slow volatility estimate to limit turnover.
    vol = ret.rolling(63, min_periods=40).std()
    stock_scale = (0.016 / vol).clip(upper=1.0)

    # Market risk: scale down as SPY volatility rises, and in a long downtrend.
    mkt = bars["mkt_close"]
    mkt_vol = mkt.pct_change().rolling(42, min_periods=30).std()
    mkt_scale = (0.0095 / mkt_vol).clip(lower=0.35, upper=1.0)

    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    trend = (mkt / mkt_avg - 1.0)
    # Gradual step between weak and healthy markets, avoiding whipsaw at the average.
    gate = (0.75 + 12.5 * trend).clip(0.5, 1.0).fillna(0.75)

    raw = (0.15 + 0.75 * tilt) * stock_scale * mkt_scale * gate
    raw = raw.fillna(0.0).clip(0.0, 1.0)

    # Only move the position when the target has changed enough to justify the cost.
    target = raw.to_numpy()
    out = np.zeros(len(target))
    held = 0.0
    for i in range(len(target)):
        if target[i] == 0.0 or abs(target[i] - held) >= 0.08:
            held = target[i]
        out[i] = held

    return pd.Series(out, index=bars.index)
