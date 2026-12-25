import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that an edge sits in short timed windows and being mostly
    # flat is fine. This stays invested and only changes how much it holds.
    close = bars["close"]
    prev = close.shift(1)
    ret = close / prev - 1.0

    # Daily turbulence: intraday range variance plus the squared opening gap.
    range_var = np.log(bars["high"] / bars["low"]) ** 2 / (4.0 * np.log(2.0))
    gap_var = np.log(bars["open"] / prev) ** 2
    turb = np.sqrt(range_var + gap_var).clip(lower=1e-4)

    # How unusual today's turbulence is against the prior month.
    surprise = np.log(turb / turb.rolling(21, min_periods=15).mean().shift(1))

    # Cap extreme returns so a single jump does not set the estimate.
    scale = ret.rolling(63, min_periods=40).std().shift(1)
    z = (ret / scale.replace(0.0, np.nan)).clip(-3.0, 3.0)

    # Link between yesterday's signed return and today's turbulence.
    # Negative: losses stir things up (usual). Positive: gains do (speculative).
    link = z.shift(1).rolling(189, min_periods=100).corr(surprise)
    link = link.replace([np.inf, -np.inf], np.nan)

    tilt = (0.5 - (link + 0.04) / 0.20).clip(0.0, 1.0)
    tilt = tilt.fillna(0.5).ewm(span=10, adjust=False).mean()

    # Volatility-scaled size keeps drawdowns contained.
    vol = ret.rolling(42, min_periods=20).std()
    size = (0.014 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    position = (0.15 + 0.85 * tilt) * size
    # Coarse steps avoid paying costs for tiny adjustments.
    position = (position * 10.0).round() / 10.0
    return position.fillna(0.0).clip(0.0, 1.0)
