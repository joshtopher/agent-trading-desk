import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    SHORT = 20      # recent window
    LONG = 100      # baseline and trend window
    BUDGET = 0.20   # annualised volatility target per stock
    STEP = 0.25     # position size increments, to limit turnover

    close = bars["close"]
    ret = close.pct_change()
    mret = bars["mkt_close"].pct_change()

    # Market is calming when recent volatility is below its baseline.
    calm = mret.rolling(SHORT).std() < mret.rolling(LONG).std()

    trend = close.rolling(LONG).mean()
    recent = close.rolling(SHORT).mean()

    enter = calm & (close > trend)
    # Leave only when both the price and its recent average are below trend.
    leave = (close < trend) & (recent < trend)

    # Size from the higher of the two volatility estimates.
    vol = np.maximum(ret.rolling(SHORT).std(), ret.rolling(LONG).std())
    size = (BUDGET / (vol * np.sqrt(252))).clip(upper=1.0)
    size = (size / STEP).round() * STEP

    enter_v = enter.to_numpy()
    leave_v = leave.to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    held = False
    for i in range(len(bars)):
        if not np.isfinite(size_v[i]) or leave_v[i]:
            held = False
        elif enter_v[i]:
            held = True
        if held:
            out[i] = size_v[i]

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
