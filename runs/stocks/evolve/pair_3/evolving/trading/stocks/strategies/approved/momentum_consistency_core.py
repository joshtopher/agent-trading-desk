import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Assumption dropped from earlier rejects: that waiting in cash for a
    # selective entry pays. Here every name is always held at some size.
    close = bars["close"]

    # Which of the last twelve non-overlapping 21-day blocks were gains.
    month_ret = close / close.shift(21) - 1.0
    blocks = {}
    for k in range(12):
        r = month_ret.shift(21 * k)
        blocks[k] = (r > 0).astype(float).where(r.notna())
    blocks = pd.DataFrame(blocks, index=bars.index)

    count = blocks.notna().sum(axis=1)
    consistency = blocks.mean(axis=1).where(count >= 6, 0.5)

    # 1/3 of months up or fewer -> core only; 2/3 or more -> full size.
    tilt = ((consistency - 1.0 / 3.0) * 3.0).clip(0.0, 1.0)
    size = 0.3 + 0.7 * tilt

    # Smaller positions in volatile names.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.22 / vol).clip(0.25, 1.0).fillna(0.5)

    # The market's own momentum: trim when SPY is down over six months,
    # and trim further when it is also down over one month.
    mkt = bars["mkt_close"]
    weak_long = mkt / mkt.shift(126) - 1.0 < 0
    weak_short = mkt / mkt.shift(21) - 1.0 < 0
    regime = pd.Series(1.0, index=bars.index)
    regime = regime.mask(weak_long, 0.6)
    regime = regime.mask(weak_long & weak_short, 0.35)

    target = size * vol_scale * regime

    # Coarse steps keep daily noise from turning into trading costs.
    target = (target * 5.0).round() / 5.0
    return target.fillna(0.0).clip(0.0, 1.0)
