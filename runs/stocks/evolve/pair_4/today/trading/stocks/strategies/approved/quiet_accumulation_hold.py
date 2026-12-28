import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    volume = bars["volume"].astype(float)

    # Where the close sits in the day's range: +1 at the high, -1 at the low.
    day_range = (high - low).replace(0, np.nan)
    location = (((close - low) - (high - close)) / day_range).fillna(0.0)

    # Volume-weighted close location over about three months (money flow).
    flow = (location * volume).rolling(63, min_periods=63).sum()
    total = volume.rolling(63, min_periods=63).sum().replace(0, np.nan)
    money_flow = flow / total

    # Wide entry/exit band to keep turnover low.
    state = pd.Series(np.nan, index=bars.index)
    state[money_flow > 0.04] = 1.0
    state[money_flow < -0.02] = 0.0
    state = state.ffill().fillna(0.0)

    # Smaller positions in volatile names, in coarse steps.
    vol = close.pct_change().rolling(21, min_periods=21).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0, np.nan)).clip(upper=1.0)
    size = ((size * 4).round() / 4).fillna(0.0)

    # Market regime: less exposure when SPY is below its long average.
    mkt = bars["mkt_close"]
    long_avg = mkt.rolling(200, min_periods=100).mean()
    mid_avg = mkt.rolling(50, min_periods=50).mean()
    regime = pd.Series(1.0, index=bars.index)
    regime[mkt < mid_avg] = 0.75
    regime[mkt < long_avg] = 0.4
    regime[(mkt < long_avg) & (mkt < mid_avg)] = 0.2

    signal = state * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
