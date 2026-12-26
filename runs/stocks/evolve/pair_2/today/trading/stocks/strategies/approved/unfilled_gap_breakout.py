import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: broad ownership stays on; unfilled gaps only decide how much of each stock.
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    close = bars["close"].astype(float)
    prev_close = close.shift(1)

    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    # typical range known before today, so a gap day does not dilute its own size
    atr = true_range.rolling(20, min_periods=20).mean().shift(1)

    h = high.to_numpy()
    l = low.to_numpy()
    a = atr.to_numpy()
    n = len(bars)
    life = 126

    balance = np.zeros(n)
    open_gaps = []  # (day created, edge price, direction, size in typical ranges)
    for t in range(n):
        still_open = []
        for gap in open_gaps:
            born, edge, side, size = gap
            if t - born >= life:
                continue
            if side > 0 and l[t] <= edge:
                continue
            if side < 0 and h[t] >= edge:
                continue
            still_open.append(gap)
        open_gaps = still_open

        if t > 0 and a[t] > 0:
            if l[t] > h[t - 1]:
                size = min((l[t] - h[t - 1]) / a[t], 2.0)
                open_gaps.append((t, h[t - 1], 1, size))
            elif h[t] < l[t - 1]:
                size = min((l[t - 1] - h[t]) / a[t], 2.0)
                open_gaps.append((t, l[t - 1], -1, size))

        total = 0.0
        for born, edge, side, size in open_gaps:
            # a gap that has just opened counts most; its weight fades with age
            total += side * (0.25 + size) * (1.0 - (t - born) / life)
        balance[t] = total

    lean = pd.Series(np.tanh(balance / 1.0), index=bars.index)
    base = 0.5 + 0.5 * lean

    # size by stock risk so that volatile names do not dominate the account
    ret = close.pct_change()
    vol = ret.rolling(40, min_periods=30).std()
    risk = (0.018 / vol).clip(upper=1.0)

    # trim when the market is below its long average
    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.5, 1.0), index=bars.index)

    target = (base * risk * regime).rolling(3, min_periods=1).mean()
    # coarse steps keep turnover, and so costs, low
    target = (target * 8.0).round() / 8.0
    return target.fillna(0.0).clip(0.0, 1.0)
