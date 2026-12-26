import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Short volatility relative to long volatility: below 1 means calming.
    stock_short = ret.rolling(20, min_periods=20).std()
    stock_long = ret.rolling(120, min_periods=80).std()
    mkt_short = mret.rolling(20, min_periods=20).std()
    mkt_long = mret.rolling(120, min_periods=80).std()

    stock_ratio = stock_short / stock_long
    mkt_ratio = mkt_short / mkt_long
    mkt_ann = mkt_short * np.sqrt(252)

    # Loose trend filters, so that a quiet slow decline is not bought.
    mkt_up = mkt > mkt.rolling(150, min_periods=100).mean()
    stock_trend = close.rolling(100, min_periods=80).mean()

    # Size to a fixed risk budget using the slower of the two volatility views.
    stock_ann = np.maximum(stock_short, stock_long) * np.sqrt(252)
    size = (0.22 / stock_ann).clip(upper=1.0)

    enter = (
        (mkt_ratio < 0.95)
        & (mkt_ann < 0.22)
        & mkt_up
        & (stock_ratio < 0.95)
        & (close > stock_trend)
    )
    # Wide exit bands keep turnover and costs low.
    leave = (
        (mkt_ratio > 1.30)
        | (mkt_ann > 0.25)
        | (stock_ratio > 1.40)
        | (close < stock_trend * 0.96)
        | ((~mkt_up) & (mkt_ratio > 1.0))
    )

    enter_v = enter.to_numpy()
    leave_v = leave.to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    pos = 0.0
    for i in range(len(bars)):
        s = size_v[i]
        if not np.isfinite(s) or leave_v[i]:
            pos = 0.0
        elif pos == 0.0:
            if enter_v[i]:
                pos = float(s)
        elif abs(s - pos) > 0.20:
            # Resize only when the risk estimate has moved a lot.
            pos = float(s)
        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
