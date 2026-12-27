import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: a price pattern or a stock's past habit says when to be in.
    # Here only trading activity, relative to the stock's own recent norm, tilts size.
    close = bars["close"]
    volume = bars["volume"].astype(float)

    # Unusual days are judged against the previous 49 sessions only.
    past = volume.shift(1).rolling(49, min_periods=30)
    heavy = (volume > past.quantile(0.9)).astype(float)
    thin = (volume < past.quantile(0.1)).astype(float)

    # Slowly fading balance of heavy versus thin days (about a month of memory).
    balance = (heavy - thin).ewm(halflife=15, adjust=False).mean()
    tilt = (0.45 + 2.5 * balance).clip(0.0, 1.0)

    # Account risk control: smaller positions in volatile names.
    ret = close.pct_change()
    vol = ret.rolling(42, min_periods=20).std() * np.sqrt(252)
    risk = (0.24 / vol).clip(upper=1.0).fillna(0.5)

    # Account risk control: cut exposure when the market is weak or turbulent.
    mkt = bars["mkt_close"]
    below = mkt < mkt.rolling(150, min_periods=60).mean()
    mkt_vol = mkt.pct_change().rolling(21, min_periods=15).std() * np.sqrt(252)
    market = pd.Series(1.0, index=bars.index)
    market[below] = 0.65
    market *= (0.20 / mkt_vol).clip(lower=0.4, upper=1.0).fillna(1.0)

    target = ((0.2 + 0.75 * tilt) * risk * market).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs.
    held = 0.0
    out = np.zeros(len(target))
    for i, t in enumerate(target.to_numpy()):
        if abs(t - held) > 0.1:
            held = t
        out[i] = held
    return pd.Series(out, index=bars.index)
