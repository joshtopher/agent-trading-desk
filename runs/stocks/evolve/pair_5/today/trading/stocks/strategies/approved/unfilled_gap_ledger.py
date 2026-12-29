import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    n = len(bars)

    # Typical daily range as a fraction of price, known before each day.
    day_range = (bars["high"] - bars["low"]) / bars["close"]
    typical = day_range.rolling(63, min_periods=20).mean().shift(1).to_numpy()

    memory = 126  # a gap stays on the ledger for about six months
    open_gaps = []  # (born, direction, far edge of the gap, weight)
    balance = np.zeros(n)

    for t in range(1, n):
        # Drop gaps that are too old or that today's range has traded back through.
        kept = []
        for born, side, edge, weight in open_gaps:
            if t - born >= memory:
                continue
            if side > 0 and low[t] <= edge:
                continue
            if side < 0 and high[t] >= edge:
                continue
            kept.append((born, side, edge, weight))
        open_gaps = kept

        scale = typical[t]
        if np.isfinite(scale) and scale > 0:
            if low[t] > high[t - 1]:
                size = (low[t] - high[t - 1]) / close[t - 1] / scale
                open_gaps.append((t, 1, high[t - 1], min(0.25 + size, 2.0)))
            elif high[t] < low[t - 1]:
                size = (low[t - 1] - high[t]) / close[t - 1] / scale
                open_gaps.append((t, -1, low[t - 1], min(0.25 + size, 2.0)))

        net = 0.0
        gross = 0.0
        for born, side, edge, weight in open_gaps:
            fade = 1.0 - 0.5 * (t - born) / memory
            net += side * weight * fade
            gross += weight * fade
        # The constant keeps a single small gap from swinging the position.
        balance[t] = net / (gross + 1.0)

    tilt = pd.Series(balance, index=bars.index)
    exposure = (0.6 + 0.5 * tilt).clip(0.15, 1.0)

    # Secondary risk limit: shrink when the whole market is far more volatile than usual.
    mkt_ret = bars["mkt_close"].pct_change()
    fast = mkt_ret.ewm(span=21, min_periods=10).std()
    usual = fast.rolling(504, min_periods=126).median()
    throttle = (usual / fast).clip(0.35, 1.0).fillna(1.0)

    position = exposure * throttle
    # Trade in steps of one tenth to avoid paying costs on tiny changes.
    position = (position * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
