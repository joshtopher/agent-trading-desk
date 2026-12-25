import numpy as np
import pandas as pd

# Premise change: earlier rejects sat mostly in cash and relied on timing short
# windows. This one stays invested and only changes size slowly.

WINDOW = 252      # days used to estimate the delayed response
MIN_OBS = 189
LAGS = 4          # SPY lags of 1..4 days
STEP = 5          # re-estimate weekly


def _adj_r2(y, x):
    design = np.column_stack([np.ones(len(y)), x])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ coef
    total = np.sum((y - y.mean()) ** 2)
    if total <= 0:
        return 0.0
    r2 = 1.0 - np.sum(resid ** 2) / total
    n, k = len(y), x.shape[1]
    return 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()
    ret = close.pct_change()
    mret = mkt.pct_change()

    frame = pd.DataFrame({"y": ret, "m0": mret})
    for k in range(1, LAGS + 1):
        frame["m%d" % k] = mret.shift(k)
    data = frame.to_numpy(dtype=float)

    # Share of explained variation that comes only from older SPY returns.
    delay = np.full(len(bars), np.nan)
    for t in range(MIN_OBS, len(bars), STEP):
        chunk = data[max(0, t - WINDOW + 1): t + 1]
        chunk = chunk[np.isfinite(chunk).all(axis=1)]
        if len(chunk) < MIN_OBS - LAGS - 1:
            continue
        y = chunk[:, 0]
        full = _adj_r2(y, chunk[:, 1:])
        now = _adj_r2(y, chunk[:, 1:2])
        if full > 0.02:
            delay[t] = float(np.clip(1.0 - max(now, 0.0) / full, 0.0, 1.0))
        else:
            # barely linked to the market at all: treat as moderately neglected
            delay[t] = 0.05
    delay = pd.Series(delay, index=bars.index).ffill()

    # Smooth the noisy estimate over a quarter; neutral during warm-up.
    smooth = delay.rolling(63, min_periods=1).mean()
    score = (smooth / 0.12).clip(0.0, 1.0).fillna(0.4)
    weight = 0.35 + 0.65 * score

    # Risk control: size by the stock's own volatility.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.22 / vol).clip(upper=1.0).fillna(0.5)

    # Smaller book when the market is below its long average.
    long_avg = mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(mkt < long_avg, 0.6, 1.0), index=bars.index)

    target = (weight * vol_scale * market_scale).clip(0.0, 1.0)
    # Coarse steps keep turnover and costs low.
    target = (target * 10).round() / 10
    return target.fillna(0.0)
