import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the steadiness of trading activity, not price direction,
    # tells which holdings carry better-paid risk.
    volume = bars["volume"].astype(float)
    log_vol = np.log(volume.where(volume > 0))

    # Dispersion of log volume over about a quarter (unaffected by share scale).
    dispersion = log_vol.rolling(63, min_periods=42).std()

    # Level view: the same fixed scale for every stock.
    level = ((0.60 - dispersion) / 0.30).clip(0.0, 1.0)

    # Own-history view: is volume steadier than is normal for this name?
    usual = dispersion.rolling(504, min_periods=126).median()
    ratio = dispersion / usual.where(usual > 0)
    relative = ((1.35 - ratio) / 0.60).clip(0.0, 1.0)
    relative = relative.fillna(level)

    score = 0.6 * level + 0.4 * relative
    target = (0.15 + 0.85 * score).where(dispersion.notna(), 0.5)

    # Mild market throttle: hold less while SPY is below its long average.
    market = bars["mkt_close"].astype(float)
    long_avg = market.rolling(200, min_periods=100).mean()
    weak = market < long_avg
    target = target.where(~weak, target * 0.65)

    # Step band: only move when the target is clearly different, to save costs.
    values = target.to_numpy(dtype=float)
    out = np.zeros(len(values))
    held = 0.0
    for i, value in enumerate(values):
        if np.isfinite(value) and abs(value - held) >= 0.2:
            held = round(value * 5.0) / 5.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
