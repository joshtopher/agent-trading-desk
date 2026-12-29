import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Smoothed six-month rank, so one noisy day does not flip the position
    rank = bars["xs_rank_126"].rolling(10, min_periods=10).mean()

    stock_trend = close.rolling(100, min_periods=100).mean()
    mkt_trend = mkt.rolling(150, min_periods=150).mean()

    # Annualised volatility of the stock over about three months
    vol = close.pct_change().rolling(63, min_periods=63).std() * np.sqrt(252)

    enter = (
        (rank > 0.70)
        & (close > stock_trend)
        & (mkt > mkt_trend * 1.01)
    )
    leave = (
        (rank < 0.50)
        | (close < stock_trend * 0.97)
        | (mkt < mkt_trend * 0.98)
    )

    # Less money in wilder names, in coarse steps to avoid constant resizing
    size = (0.25 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    enter_v = enter.to_numpy()
    leave_v = leave.to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    held = 0.0
    for i in range(len(bars)):
        if held > 0.0:
            if leave_v[i]:
                held = 0.0
            elif np.isfinite(size_v[i]) and abs(size_v[i] - held) >= 0.5:
                held = float(size_v[i])
        elif enter_v[i] and not leave_v[i] and np.isfinite(size_v[i]):
            held = float(size_v[i])
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
