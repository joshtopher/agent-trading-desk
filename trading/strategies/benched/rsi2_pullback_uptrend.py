"""rsi2_pullback_uptrend: In long-term uptrends (close > 200d SMA), sharp 2-day oversold dips (RSI2 < 10) tend to mean-revert within days.
Buy the dip, exit on bounce above 5d SMA or a 10-day time stop; low market exposure caps drawdown."""

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma200 = close.rolling(200, min_periods=200).mean()
    sma5 = close.rolling(5, min_periods=5).mean()
    rsi2 = _rsi(close, 2)

    c = close.to_numpy()
    s200 = sma200.to_numpy()
    s5 = sma5.to_numpy()
    r = rsi2.to_numpy()

    pos = np.zeros(len(c))
    held = 0.0
    days = 0
    for t in range(len(c)):
        if np.isnan(s200[t]) or np.isnan(s5[t]):
            held = 0.0
        elif held == 0.0:
            if c[t] > s200[t] and r[t] < 10:
                held, days = 1.0, 0
        else:
            days += 1
            # ponytail: fixed 10-day time stop; no price stop, low exposure keeps DD small
            if c[t] > s5[t] or days >= 10:
                held = 0.0
        pos[t] = held
    return pd.Series(pos, index=bars.index)
