import numpy as np
import pandas as pd

# Flat by default. A position is opened only when a stock escapes upward from a
# base that was tight compared with its own past year, and it is closed when the
# escape fails, gives back too much, or simply gets old.

BASE_DAYS = 20       # length of the base
HISTORY = 252        # how far back "tight for this stock" is judged
TIGHT_RANK = 0.40    # base width must be in the lowest 40% of its own history
MAX_HOLD = 45        # trading days
TRAIL_ATR = 3.0      # give-back allowed from the best close, in average ranges
TARGET_VOL = 0.25    # annualized; wilder names get smaller positions


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    prev_close = close.shift(1)

    # The base ends yesterday, so today's bar can break out of it.
    base_top = high.rolling(BASE_DAYS).max().shift(1)
    base_floor = low.rolling(BASE_DAYS).min().shift(1)
    width = (base_top - base_floor) / prev_close
    width_rank = width.rolling(HISTORY, min_periods=120).rank(pct=True)

    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(BASE_DAYS).mean()

    vol = close.pct_change().rolling(63).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(lower=0.3, upper=1.0)

    entry = (close > base_top) & (width_rank <= TIGHT_RANK) & size.notna()

    c = close.to_numpy(dtype=float)
    top = base_top.to_numpy(dtype=float)
    floor = base_floor.to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    s = size.to_numpy(dtype=float)
    e = entry.to_numpy(dtype=bool)

    out = np.zeros(len(bars))
    held = False
    age = 0
    best = 0.0
    stop_level = 0.0
    weight = 0.0

    for i in range(len(bars)):
        if held:
            age += 1
            best = max(best, c[i])
            failed = c[i] < stop_level
            gave_back = c[i] < best - TRAIL_ATR * a[i]
            expired = age >= MAX_HOLD
            if expired and e[i]:
                # A fresh coil and escape renews the holding period.
                age = 0
                stop_level = (top[i] + floor[i]) / 2.0
                expired = False
            if failed or gave_back or expired:
                held = False
        elif e[i]:
            held = True
            age = 0
            best = c[i]
            # A real escape should not fall back into the lower half of the base.
            stop_level = (top[i] + floor[i]) / 2.0
            weight = s[i]  # fixed at entry to avoid paying for small resizes
        out[i] = weight if held else 0.0

    return pd.Series(out, index=bars.index).fillna(0.0).clip(0.0, 1.0)
