"""Lottery-jump discount (family: other).

Assumption dropped from the recent rejections: that an occasional entry trigger
(dip, breakout, calendar window) predicts gains well enough to earn the required
return while mostly in cash. Here the default is to be invested, and the only
decision is which stocks, at which times, deserve less capital.

Signal: the average of the 3 largest daily gains in the past 21 days. Only up
moves count, so this measures lottery-like behaviour, not ordinary volatility
or trend.
"""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Average of the three biggest up days over the past month.
    jump = ret.rolling(21, min_periods=21).apply(
        lambda x: np.sort(x)[-3:].mean(), raw=True
    ).clip(lower=0.0)

    # What is normal for this stock, using only past values.
    usual = jump.rolling(252, min_periods=126).median()

    # Absolute discount: full size for quiet names, smaller for jumpy ones.
    size = (0.025 / jump.where(jump > 0)).clip(lower=0.2, upper=1.0)
    size = size.where(jump != 0, 1.0)

    # Extra discount while jumps are unusually large for this particular stock.
    unusual = (jump / usual.where(usual > 0)) > 1.5
    size = size.where(~unusual, size * 0.5)

    # No-trade band: move only when the target differs enough, to limit costs.
    target = size.to_numpy(dtype=float)
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target):
        if np.isnan(t):
            out[i] = held
            continue
        if abs(t - held) >= 0.2 or (t == 1.0 and held < 1.0):
            held = round(float(t), 1)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
