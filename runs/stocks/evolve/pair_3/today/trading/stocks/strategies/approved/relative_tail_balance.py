import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    excess = ret - mkt.pct_change()

    # Tail shape of market-relative daily moves over the past year.
    upper = excess.rolling(252, min_periods=126).quantile(0.95)
    lower = -excess.rolling(252, min_periods=126).quantile(0.05)
    ratio = upper / lower.where(lower > 1e-6)

    # 0 = downside tail much larger, 1 = upside tail much larger.
    # Neutral when unknown (early history, or SPY against itself).
    balance = ((ratio - 0.8) / 0.5).clip(0.0, 1.0)
    balance = balance.rolling(21, min_periods=1).mean().fillna(0.5)

    # Risk budget: smaller positions in volatile names.
    vol = ret.ewm(span=42, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.25 / vol).clip(upper=1.0)

    # Smooth market brake: full above the 200-day average, lower below it.
    avg = mkt.rolling(200, min_periods=100).mean()
    gap = mkt / avg - 1.0
    brake = (0.75 + gap * 8.0).clip(0.45, 1.0).fillna(0.75)

    target = (0.20 + 0.65 * balance) * vol_scale * brake
    target = target.fillna(0.0).clip(0.0, 1.0)

    # No-trade band: move only when the target drifts far enough.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, t in enumerate(values):
        if abs(t - held) >= 0.08 or (t == 0.0 and held > 0.0):
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index)
