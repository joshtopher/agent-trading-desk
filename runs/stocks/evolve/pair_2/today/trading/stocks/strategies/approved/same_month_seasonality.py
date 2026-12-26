import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    # Integer month keys. The position is held on the next business day, so
    # its month is known from the calendar alone.
    key = np.asarray(idx.year * 12 + idx.month - 1)
    nxt = idx + pd.offsets.BDay(1)
    target = np.asarray(nxt.year * 12 + nxt.month - 1)

    full = np.arange(key.min(), key.max() + 1)
    stock_m = pd.Series(close.to_numpy(), index=key).groupby(level=0).last().reindex(full)
    mkt_m = pd.Series(mkt.to_numpy(), index=key).groupby(level=0).last().reindex(full)
    excess = (stock_m / stock_m.shift(1) - 1.0) - (mkt_m / mkt_m.shift(1) - 1.0)

    # Same calendar month in up to 5 earlier years (all complete months).
    past = np.column_stack(
        [excess.reindex(target - 12 * k).to_numpy() for k in range(1, 6)]
    )
    count = np.sum(~np.isnan(past), axis=1)
    mean = np.nansum(past, axis=1) / np.maximum(count, 1)

    # Typical size of a monthly excess return, from completed months only.
    spread = excess.rolling(36, min_periods=12).std()
    typical = spread.reindex(key - 1).to_numpy()

    with np.errstate(invalid="ignore", divide="ignore"):
        score = mean / typical * np.sqrt(count)
    score = np.where((count >= 2) & np.isfinite(score), score, 0.0)

    base = 0.55 + 0.40 * np.tanh(score)

    # Volatility trim.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.28 / vol).clip(upper=1.0).fillna(0.6)

    # Market state with a 2% band to avoid flipping back and forth.
    avg = mkt.rolling(200, min_periods=60).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[mkt > avg * 1.01] = 1.0
    state[mkt < avg * 0.99] = 0.35
    state = state.ffill().fillna(1.0)

    raw = pd.Series(base, index=bars.index) * size * state

    # Only move the position when the target has shifted materially.
    out = np.zeros(len(raw))
    held = 0.0
    for i, value in enumerate(raw.to_numpy()):
        if np.isfinite(value) and (abs(value - held) >= 0.15 or (value < 0.05 and held > 0)):
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
