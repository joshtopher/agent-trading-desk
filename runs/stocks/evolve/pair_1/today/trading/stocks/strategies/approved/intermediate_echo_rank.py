import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Cross-sectional rank of the return from about 12 to 6 months ago.
    # Shifting the 126-day rank by 126 days uses only past data.
    older_rank = bars["xs_rank_126"].shift(126)
    # Average over a month so that one noisy day does not flip the position.
    older_rank = older_rank.rolling(21, min_periods=1).mean().fillna(0.5)

    # A small core for everyone, more for the older leaders.
    tilt = ((older_rank - 0.2) / 0.6).clip(0.0, 1.0)
    weight = 0.2 + 0.8 * tilt

    # Size by the stock's own volatility so no single name dominates risk.
    daily = close.pct_change()
    vol = daily.rolling(63, min_periods=20).std() * np.sqrt(252)
    scale = (0.20 / vol.replace(0.0, np.nan)).clip(0.2, 1.0).fillna(0.4)

    target = (weight * scale).clip(0.0, 1.0)

    # Coarse steps keep turnover, and so trading costs, low.
    target = (target * 10).round() / 10

    return target.fillna(0.0).clip(0.0, 1.0)
