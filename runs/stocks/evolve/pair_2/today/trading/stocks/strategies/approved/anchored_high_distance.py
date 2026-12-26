import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: rare, narrow entry patterns earn enough after costs.
    # This rule instead holds a broad book continuously and changes it slowly.
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=42).std() * np.sqrt(252)
    vol = vol.clip(lower=0.12)

    high = close.rolling(252, min_periods=126).max()
    # Shortfall from the 52-week high, in units of the stock's annual volatility
    distance = ((1.0 - close / high) / vol).rolling(5, min_periods=3).mean()

    # Market state: how far SPY sits below its own 52-week high
    mkt_high = mkt.rolling(252, min_periods=126).max()
    mkt_gap = 1.0 - mkt / mkt_high

    # Smaller positions for more volatile names
    size = (0.25 / vol).clip(upper=1.0)

    d_values = distance.to_numpy()
    g_values = mkt_gap.to_numpy()
    s_values = size.to_numpy()

    out = np.zeros(len(bars))
    holding = False
    market_ok = True
    position = 0.0

    for i in range(len(bars)):
        d = d_values[i]
        g = g_values[i]
        s = s_values[i]

        if np.isnan(d) or np.isnan(g) or np.isnan(s):
            out[i] = 0.0
            continue

        # Wide bands on both switches to avoid churn
        if not holding and d < 0.35:
            holding = True
        elif holding and d > 0.70:
            holding = False

        if market_ok and g > 0.09:
            market_ok = False
        elif not market_ok and g < 0.06:
            market_ok = True

        if holding:
            target = s if market_ok else 0.35 * s
        else:
            target = 0.0

        # Only resize on a material change
        if target == 0.0 or position == 0.0 or abs(target - position) >= 0.2:
            position = target

        out[i] = position

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
