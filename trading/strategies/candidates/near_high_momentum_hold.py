"""near_high_momentum_hold: Stocks trading near their 252-day high with positive 6-month momentum tend to keep drifting up (52-week-high effect).
Hold while close is within 8% of the high and above the 100d SMA; exit when the trend breaks, with a 3-day confirmation to limit churn."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high252 = close.rolling(252, min_periods=120).max()
    sma100 = close.rolling(100).mean()
    mom126 = close / close.shift(126) - 1.0

    near_high = close >= 0.92 * high252
    trend_ok = (close > sma100) & (mom126 > 0)
    cond = (near_high & trend_ok).fillna(False)

    # Entry: condition true 3 days in a row. Exit: close below 100d SMA or >12% below high.
    entry = cond.rolling(3).sum() == 3
    broken = ((close < sma100) | (close < 0.88 * high252)).fillna(True)

    pos = []
    state = 0.0
    for e, b in zip(entry.values, broken.values):
        if state == 0.0 and e:
            state = 1.0
        elif state == 1.0 and b:
            state = 0.0
        pos.append(state)
    return pd.Series(pos, index=bars.index, dtype=float)
