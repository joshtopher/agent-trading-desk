import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Volume family: hold stocks under persistent accumulation (money flow)."""
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    volume = bars["volume"].astype(float)

    # Where the close sits in the day's range: -1 at the low, +1 at the high.
    day_range = (high - low).replace(0.0, np.nan)
    location = (((close - low) - (high - close)) / day_range).clip(-1.0, 1.0).fillna(0.0)

    # Volume-weighted close location over about three months (Chaikin money flow).
    total_volume = volume.rolling(63, min_periods=63).sum().replace(0.0, np.nan)
    flow = (location * volume).rolling(63, min_periods=63).sum() / total_volume

    # Wide entry/exit band so that positions change rarely.
    state = pd.Series(np.nan, index=bars.index)
    state[flow > 0.06] = 1.0
    state[flow < 0.0] = 0.0
    state = state.ffill().fillna(0.0)

    # Smaller size for volatile names, in coarse steps to limit rebalancing costs.
    vol = close.pct_change().rolling(63, min_periods=63).std() * np.sqrt(252.0)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(0.0, 1.0)
    size = (size * 4.0).round() / 4.0

    # Half size while the market is below its long average. A 2% buffer avoids flip-flopping.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(150, min_periods=100).mean()
    regime = pd.Series(np.nan, index=bars.index)
    regime[mkt > mkt_avg * 1.01] = 1.0
    regime[mkt < mkt_avg * 0.99] = 0.5
    regime = regime.ffill().fillna(1.0)

    signal = state * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
