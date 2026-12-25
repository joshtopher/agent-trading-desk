import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Steady trading activity tilt.

    Dropped premise: that an edge comes from timing entries into short windows.
    This stays invested and only tilts size slowly, so turnover is low.
    """
    close = bars["close"].astype(float)
    volume = bars["volume"].astype(float)

    # Variability of trading activity: unitless, so comparable across stocks.
    log_vol = np.log(volume.where(volume > 0))
    spread = log_vol.rolling(126, min_periods=63).std()

    # Level: how steady is this stock in absolute terms (fixed, wide scale).
    level = ((0.60 - spread) / 0.35).clip(0.0, 1.0)

    # Change: how steady is it against its own past two years.
    own = 1.0 - spread.rolling(504, min_periods=126).rank(pct=True)

    tilt = 0.6 * level + 0.4 * own.fillna(0.5)
    tilt = tilt.where(spread.notna(), 0.5)
    tilt = tilt.ewm(span=21, adjust=False).mean()

    # Volatility-scaled size keeps account risk even across names and regimes.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.18 / vol.where(vol > 0)).clip(upper=1.0)

    target = size * (0.15 + 0.85 * tilt)

    # Coarse steps avoid paying costs for tiny adjustments.
    target = (target * 20).round() / 20

    return target.fillna(0.0).clip(0.0, 1.0)
