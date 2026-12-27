import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Market regime: the share of SPY's recent variance that came from down days.
    mkt_ret = bars["mkt_close"].pct_change()
    down_var = (mkt_ret.clip(upper=0) ** 2).rolling(42, min_periods=30).sum()
    all_var = (mkt_ret ** 2).rolling(42, min_periods=30).sum()
    share = (down_var / all_var.replace(0, np.nan)).ewm(span=5, adjust=False).mean()

    # 1 when up days dominate (share <= 0.42), 0 when down days dominate (>= 0.60).
    regime = ((0.60 - share) / 0.18).clip(0.0, 1.0).fillna(0.5)

    # Move in steps, and only after a clear change, to keep costs low.
    steps = []
    held = 0.5
    for value in regime.to_numpy():
        if abs(value - held) >= 0.25 or (value in (0.0, 1.0) and value != held):
            held = float(value)
        steps.append(held)
    level = pd.Series(steps, index=bars.index)

    # Slow per-stock risk scale so that wild names do not dominate the account.
    ret = bars["close"].pct_change()
    vol = ret.rolling(126, min_periods=40).std() * np.sqrt(252)
    size = (0.28 / vol.replace(0, np.nan)).clip(0.3, 1.0).fillna(0.5)
    # Resize only when the target size has moved materially.
    sizes = []
    current = 0.5
    for value in size.to_numpy():
        if abs(value - current) >= 0.1:
            current = float(value)
        sizes.append(current)
    size = pd.Series(sizes, index=bars.index)

    signal = size * (0.2 + 0.75 * level)
    return signal.clip(0.0, 1.0).fillna(0.0)
