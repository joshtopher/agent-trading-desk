import numpy as np
import pandas as pd

# The recent rejects leaned on a short-lived price event or on loading up on risk.
# This one instead stays invested and tilts slowly on how a two-year return record
# looks to a prospect-theory investor (Barberis, Mukherjee and Wang, 2016).

WEEKS = 104
MIN_WEEKS = 52


def _weight(p, g):
    p = np.clip(p, 0.0, 1.0)
    return p ** g / (p ** g + (1.0 - p) ** g) ** (1.0 / g)


def _prospect_value(x):
    x = np.sort(x)
    n = len(x)
    sd = x.std()
    if not sd > 0:
        return np.nan
    x = x / sd
    i = np.arange(1, n + 1)
    # losses are weighted from the worst up, gains from the best down
    w_loss = _weight(i / n, 0.69) - _weight((i - 1) / n, 0.69)
    w_gain = _weight((n - i + 1) / n, 0.61) - _weight((n - i) / n, 0.61)
    mag = np.abs(x) ** 0.88
    value = np.where(x < 0, -2.25 * mag * w_loss, mag * w_gain)
    return value.sum()


def _rolling_appeal(price):
    weekly = price.pct_change(5, fill_method=None)
    # non-overlapping weeks ending today, 5 days ago, 10 days ago, ...
    table = np.column_stack([weekly.shift(5 * k).to_numpy(dtype=float) for k in range(WEEKS)])
    out = np.full(len(price), np.nan)
    for t in range(len(price)):
        row = table[t]
        row = row[np.isfinite(row)]
        if len(row) >= MIN_WEEKS:
            out[t] = _prospect_value(row)
    return pd.Series(out, index=price.index)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    # appeal relative to the market's own record; lower appeal -> larger position
    gap = _rolling_appeal(close) - _rolling_appeal(mkt)
    gap = gap.rolling(21, min_periods=1).mean()
    tilt = np.tanh(gap / 0.15).fillna(0.0)
    base = 0.62 - 0.33 * tilt

    # keep very volatile names from dominating account risk
    stock_vol = close.pct_change(fill_method=None).rolling(63, min_periods=20).std()
    size = np.sqrt((0.020 / stock_vol).clip(upper=1.0)).fillna(0.8)

    # market stress throttle
    mret = mkt.pct_change(fill_method=None)
    fast = mret.rolling(21, min_periods=10).std()
    slow = mret.rolling(252, min_periods=60).std()
    calm = (slow / fast).clip(lower=0.5, upper=1.0).fillna(1.0)
    trend = mkt.rolling(200, min_periods=60).mean()
    weak = pd.Series(np.where(mkt < trend, 0.7, 1.0), index=bars.index)

    target = (base * size * calm * weak).clip(0.0, 1.0)
    # coarse steps limit turnover
    target = (target * 10).round() / 10
    return target.fillna(0.0)
