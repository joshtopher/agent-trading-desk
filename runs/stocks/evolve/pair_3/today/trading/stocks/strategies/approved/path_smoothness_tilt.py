import numpy as np
import pandas as pd

# Assumption dropped from earlier rejects: that waiting in cash for a special
# entry event pays enough. This one is always invested and only tilts the size.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Path shape: share of up days minus share of down days over six months.
    day_sign = np.sign(ret)
    balance = day_sign.rolling(126, min_periods=63).mean()
    total = close / close.shift(126) - 1.0
    total = total.fillna(close / close.shift(63) - 1.0)

    # Default size when the path says nothing clear.
    shape = pd.Series(0.55, index=bars.index)
    # Gain made of many small up days: the most persistent kind.
    shape[(total > 0) & (balance > 0.07)] = 0.95
    # Gain that came from a few jumps while most days were not up.
    shape[(total > 0) & (balance <= 0.0)] = 0.35
    # Steady grind lower: bad news arriving slowly.
    shape[(total < 0) & (balance < -0.02)] = 0.15

    # Risk sizing by the stock's own volatility.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.28 / vol).clip(lower=0.3, upper=1.0).fillna(0.5)

    # Weak market: below its long average, carry less.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    # Smooth the target so that threshold flicker does not churn.
    target = (shape * size * market).rolling(10, min_periods=1).mean()

    # Trade only when the target moves meaningfully.
    out = np.zeros(len(bars))
    held = 0.0
    for i, want in enumerate(target.to_numpy()):
        if not np.isnan(want) and abs(want - held) >= 0.1:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
