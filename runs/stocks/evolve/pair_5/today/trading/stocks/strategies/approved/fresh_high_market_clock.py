import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    mkt = bars["mkt_close"].ffill()
    close = bars["close"]

    # Market clock: how long since SPY last closed at a 63-day high.
    high = mkt.rolling(63, min_periods=63).max()
    at_high = (mkt >= high).to_numpy()
    gap = (mkt / high - 1.0).to_numpy()

    # Stock size: smaller for wilder names, never a price-direction view.
    vol = close.pct_change().rolling(63, min_periods=63).std()
    size = (0.013 / vol).clip(upper=1.0).to_numpy()

    out = np.zeros(len(bars))
    age = 10_000
    on = False
    held = 0.0

    for i in range(len(bars)):
        age = 0 if at_high[i] else age + 1

        if np.isnan(gap[i]) or np.isnan(size[i]):
            on = False
            held = 0.0
            continue

        # Wide gap between the entry and exit rules limits turnover.
        if not on and age <= 5:
            on = True
        elif on and (age > 40 or gap[i] < -0.045):
            on = False

        if not on:
            held = 0.0
        else:
            target = np.round(size[i] * 4.0) / 4.0
            # Resize only on a clear change in volatility, not on noise.
            if held == 0.0 or abs(size[i] - held) > 0.25:
                held = float(np.clip(target, 0.25, 1.0))

        out[i] = held

    return pd.Series(out, index=bars.index)
