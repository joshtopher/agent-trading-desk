import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no entry timing and no price direction. Every name is always
    # held, and only the size changes with how unsettled the stock is
    # compared with its own normal behaviour.
    high = bars["high"]
    low = bars["low"]
    open_ = bars["open"]
    close = bars["close"]

    # Daily variance from the intraday range (Parkinson) plus the overnight gap.
    hl = np.log(high / low.where(low > 0))
    gap = np.log(open_ / close.shift(1))
    day_var = hl.pow(2) / (4.0 * np.log(2.0)) + gap.pow(2).fillna(0.0)
    day_var = day_var.replace([np.inf, -np.inf], np.nan)

    # Cap single-day shocks at a multiple of the trailing typical day, so one
    # earnings print does not dominate the recent estimate.
    typical = day_var.rolling(63, min_periods=20).median().shift(1)
    capped = day_var.where(typical.isna() | (day_var <= 12.0 * typical), 12.0 * typical)

    recent = capped.ewm(span=15, min_periods=10).mean()
    # The stock's own normal: the median of the recent estimate over a year.
    normal = recent.rolling(252, min_periods=80).median()
    ratio = np.sqrt(recent / normal.where(normal > 0))

    # Quiet against itself -> near full size; swelling ranges -> small size.
    size = (1.0 - 1.1 * (ratio - 0.8)).clip(lower=0.15, upper=1.0)
    size = size.fillna(0.5)

    # Gentle level adjustment so very wild names do not dominate account risk.
    annual = np.sqrt(normal * 252.0)
    level = np.sqrt(0.28 / annual.where(annual > 0)).clip(upper=1.0)
    size = size * level.fillna(0.8)

    # No-trade band: move only when the target has shifted materially.
    target = size.to_numpy(dtype=float)
    out = np.zeros(len(target))
    held = 0.0
    for i in range(len(target)):
        value = target[i]
        if np.isfinite(value) and abs(value - held) >= 0.15:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
