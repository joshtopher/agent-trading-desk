import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Average excess return over the market, measured only on market down days.
    excess_down = (ret - mret).where(mret < 0)
    edge = excess_down.rolling(63, min_periods=20).mean()

    # Relative strength line against its own trend.
    ratio = close / mkt
    ratio_trend = ratio / ratio.rolling(100, min_periods=100).mean() - 1.0

    # Hysteresis: stricter to enter than to stay, to avoid churn.
    enter = (edge > 0.001) & (ratio_trend > 0.01)
    leave = (edge < 0.0) | (ratio_trend < -0.03)

    held = np.zeros(len(bars))
    state = 0.0
    for i, (go_in, go_out) in enumerate(zip(enter.to_numpy(), leave.to_numpy())):
        if go_out:
            state = 0.0
        elif go_in:
            state = 1.0
        held[i] = state

    # Volatility-scaled size in coarse steps, so small vol changes do not trade.
    vol = ret.rolling(42, min_periods=42).std() * math.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    # Halve exposure when the market is below its long average.
    weak_market = mkt < mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(weak_market, 0.5, 1.0), index=bars.index)

    signal = pd.Series(held, index=bars.index) * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
