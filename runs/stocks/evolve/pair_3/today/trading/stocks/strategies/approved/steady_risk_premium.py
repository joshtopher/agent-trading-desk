import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the STABILITY of a stock's risk (volatility of volatility),
    # not any price event, date or pattern, decides how much of it to hold.
    close = bars["close"]
    ret = close.pct_change()

    # Two-week average of the daily high-low range: a low-noise risk reading.
    day_range = np.log(bars["high"] / bars["low"])
    short_risk = day_range.rolling(10, min_periods=10).mean()

    # How much that reading has moved around over six months, per unit of its
    # own level. This is scale free, so calm and wild stocks are comparable.
    avg = short_risk.rolling(126, min_periods=63).mean()
    std = short_risk.rolling(126, min_periods=63).std()
    instability = std / avg.replace(0.0, np.nan)

    # Low instability -> near 1, high instability -> near 0.
    steadiness = ((0.55 - instability) / 0.35).clip(0.0, 1.0).fillna(0.4)
    size = 0.25 + 0.65 * steadiness

    # Lighter in names whose risk level is high, to limit drawdowns.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.30 / vol.replace(0.0, np.nan)).clip(0.4, 1.0).fillna(0.6)

    # Trim when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    weak = (mkt < mkt_avg * 0.98).to_numpy()
    market_scale = np.where(weak, 0.55, 1.0)

    target = (size * vol_scale * market_scale).clip(0.0, 1.0).to_numpy()

    # No-trade band: only move when the target has drifted enough, to save costs.
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target):
        if np.isfinite(t) and abs(t - held) >= 0.12:
            held = round(float(t), 2)
        out[i] = held

    return pd.Series(out, index=bars.index)
