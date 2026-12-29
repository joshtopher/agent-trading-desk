import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Six-month return and path, skipping the latest two weeks (short-term noise).
    skip = 10
    window = 126
    momentum = close.shift(skip) / close.shift(skip + window) - 1.0

    # Steadiness: share of up days minus share of down days.
    direction = np.sign(ret)
    steadiness = direction.shift(skip).rolling(window, min_periods=window).mean()

    vol = ret.rolling(63, min_periods=63).std() * np.sqrt(252)
    raw_size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_weak = (mkt < mkt_avg).to_numpy()

    mom = momentum.to_numpy()
    steady = steadiness.to_numpy()
    size = raw_size.to_numpy()

    out = np.zeros(len(bars))
    holding = False
    held_size = 0.0

    for i in range(len(bars)):
        if np.isnan(mom[i]) or np.isnan(steady[i]) or np.isnan(size[i]):
            holding = False
            continue

        if holding:
            # Wide exit band to limit turnover.
            if mom[i] < 0.0 or steady[i] < 0.0:
                holding = False
        elif mom[i] > 0.05 and steady[i] > 0.05:
            holding = True
            held_size = size[i]

        if not holding:
            continue

        # Resize only on a material change in volatility.
        if abs(size[i] - held_size) > 0.2 * held_size:
            held_size = size[i]

        out[i] = held_size * (0.5 if mkt_weak[i] else 1.0)

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
