import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that rare entry events earn enough while mostly flat.
    # Here every name is always held; only its size changes.
    close = bars["close"]
    ret = close.pct_change()

    # Annualised volatility, using only past and current bars
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol = vol.clip(lower=0.10)

    # Distance below the 52-week closing high, in units of the stock's own
    # volatility, so that jumpy names are not penalised just for being jumpy
    high = close.rolling(252, min_periods=60).max()
    gap = ((1.0 - close / high) / vol).rolling(5, min_periods=1).mean()

    # Smooth ramp: full weight near the high, a small stake far below it
    anchor = (1.0 - (gap - 0.25) / 1.25 * 0.8).clip(lower=0.2, upper=1.0)
    anchor = anchor.where(gap.notna(), 0.5)

    risk = (0.24 / vol).clip(lower=0.25, upper=1.0).fillna(0.4)

    # The same anchor applied to the market: trim when SPY is far off its high
    mkt = bars["mkt_close"]
    mkt_high = mkt.rolling(252, min_periods=60).max()
    mkt_gap = (1.0 - mkt / mkt_high).rolling(5, min_periods=1).mean()
    market = (1.0 - (mkt_gap - 0.05) * 4.0).clip(lower=0.5, upper=1.0).fillna(1.0)

    target = (anchor * risk * market).clip(0.0, 1.0).fillna(0.0)

    # Deadband: only trade when the target moves enough to be worth the cost
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, t in enumerate(values):
        if abs(t - held) >= 0.10:
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index)
