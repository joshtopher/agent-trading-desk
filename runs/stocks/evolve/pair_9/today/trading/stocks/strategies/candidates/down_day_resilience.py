import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mkt_ret = mkt.pct_change()

    # Average amount the stock beats the market on market down days,
    # measured in units of the stock's own daily volatility.
    excess_down = (ret - mkt_ret).where(mkt_ret < 0)
    down_edge = excess_down.rolling(126, min_periods=40).mean()
    vol_long = ret.rolling(126, min_periods=80).std()
    resilience = down_edge / vol_long.replace(0.0, np.nan)

    trend_line = close.rolling(100, min_periods=100).mean()

    # Wide entry and exit bands so positions are not flipped by noise.
    enter = (resilience > 0.12) & (close > trend_line * 1.01)
    leave = (resilience < 0.03) | (close < trend_line * 0.96)

    held = np.zeros(len(bars))
    state = 0.0
    enter_values = enter.to_numpy()
    leave_values = leave.to_numpy()
    for i in range(len(bars)):
        if state == 0.0 and enter_values[i]:
            state = 1.0
        elif state == 1.0 and leave_values[i]:
            state = 0.0
        held[i] = state

    # Smaller size for volatile names, in quarter steps to limit trading.
    vol_short = ret.rolling(42, min_periods=30).std()
    size = (0.018 / vol_short.replace(0.0, np.nan)).clip(0.25, 1.0)
    size = (size * 4).round() / 4

    # Reduce exposure while the market is below its long average.
    mkt_line = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < mkt_line, 0.6, 1.0), index=bars.index)

    signal = pd.Series(held, index=bars.index) * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
