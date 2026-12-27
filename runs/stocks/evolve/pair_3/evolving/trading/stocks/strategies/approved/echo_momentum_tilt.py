import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Peer rank of the return from about 12 to 6 months ago (past rows only).
    older_rank = bars["xs_rank_126"].shift(126)
    # Smooth over a month so that positions change slowly.
    older_rank = older_rank.rolling(21, min_periods=1).mean().fillna(0.5)

    # Core holding in every name, plus a tilt toward the older leaders.
    weight = 0.25 + 0.75 * ((older_rank - 0.2) / 0.6).clip(0.0, 1.0)

    # Volatility sizing: quick to shrink in turbulence, slow to grow back.
    ret = bars["close"].pct_change()
    fast = ret.rolling(21, min_periods=10).std()
    slow = ret.rolling(126, min_periods=21).std()
    vol = pd.concat([fast, slow], axis=1).max(axis=1) * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.4)

    # Round to coarse steps to avoid paying costs on tiny changes.
    position = ((weight * size) * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
