import numpy as np
import pandas as pd

SHORT = 20          # days: recent volatility and price
LONG = 100          # days: normal volatility and trend
CALM = 1.0          # enter when recent volatility is below normal
STRESS = 1.3        # leave when recent volatility is well above normal
RISK_BUDGET = 0.20  # annualised volatility targeted per position


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mret = bars["mkt_close"].pct_change()

    stock_short = ret.rolling(SHORT, min_periods=SHORT).std()
    stock_long = ret.rolling(LONG, min_periods=LONG).std()
    mkt_short = mret.rolling(SHORT, min_periods=SHORT).std()
    mkt_long = mret.rolling(LONG, min_periods=LONG).std()

    stock_ratio = stock_short / stock_long
    mkt_ratio = mkt_short / mkt_long

    # Comparing two averages avoids flipping on every touch of the trend line.
    price_short = close.rolling(SHORT, min_periods=SHORT).mean()
    price_long = close.rolling(LONG, min_periods=LONG).mean()
    uptrend = price_short > price_long

    # Size on the higher of the two volatility views.
    stock_ann = np.maximum(stock_short, stock_long) * np.sqrt(252)
    size = (RISK_BUDGET / stock_ann).clip(upper=1.0)

    enter = (mkt_ratio < CALM) & (stock_ratio < CALM) & uptrend
    leave = (mkt_ratio > STRESS) | (stock_ratio > STRESS) | (~uptrend)

    enter_v = enter.to_numpy()
    leave_v = leave.to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    pos = 0.0
    for i in range(len(bars)):
        if leave_v[i]:
            pos = 0.0
        elif pos == 0.0 and enter_v[i] and np.isfinite(size_v[i]):
            # Size is fixed at entry, so there is no resizing turnover.
            pos = float(size_v[i])
        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
