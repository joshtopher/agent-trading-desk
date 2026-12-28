"""Low market correlation.

Premise: stocks whose moves are mostly their own diversify a portfolio and
should carry a better return per unit of portfolio risk than index-like names.
No dip entries, price trend or momentum ranking is used.
"""

import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    stock = bars["close"].pct_change()
    market = bars["mkt_close"].pct_change()

    # Two correlation horizons, averaged so that one outlier day matters less.
    corr_mid = stock.rolling(126, min_periods=63).corr(market)
    corr_long = stock.rolling(252, min_periods=126).corr(market)
    corr_long = corr_long.fillna(corr_mid)
    corr = (0.5 * corr_mid + 0.5 * corr_long).replace([np.inf, -np.inf], np.nan)

    # Linear tilt: correlation of 0.30 or less is full size, 0.80 or more is
    # the floor. Unknown correlation (early history) gets a middle weight.
    tilt = ((0.80 - corr) / 0.50).clip(lower=0.2, upper=1.0).fillna(0.5)

    # Whole-book risk control from the market's own recent volatility.
    spy_vol = market.rolling(20, min_periods=10).std() * math.sqrt(252)
    risk = (0.16 / spy_vol).clip(lower=0.3, upper=1.0).fillna(0.7)

    target = (tilt * risk).clip(0.0, 1.0)

    # Trade only when the target has moved enough, to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, x in enumerate(values):
        if not np.isfinite(x):
            x = held
        if abs(x - held) >= 0.15:
            held = round(float(x) * 10.0) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
