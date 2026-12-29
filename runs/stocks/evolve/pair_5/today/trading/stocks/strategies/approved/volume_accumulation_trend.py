import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"].astype(float)
    ret = close.pct_change()

    # Accumulation: share of the last 63 days' volume on up days minus down days.
    signed = np.sign(ret) * volume
    total = volume.rolling(63).sum()
    balance = signed.rolling(63).sum() / total.where(total > 0)

    trend = close.rolling(100).mean()
    mkt = bars["mkt_close"]
    mkt_trend = mkt.rolling(200).mean()
    vol = ret.rolling(63).std() * np.sqrt(252)

    enter = (balance > 0.10) & (close > trend) & (mkt > mkt_trend)
    leave = (balance < 0.0) | (close < 0.95 * trend) | (mkt < 0.98 * mkt_trend)

    position = np.zeros(len(bars))
    held = 0.0
    for i in range(len(bars)):
        if held > 0.0:
            if leave.iloc[i]:
                held = 0.0
        elif enter.iloc[i] and not leave.iloc[i]:
            v = vol.iloc[i]
            if np.isfinite(v) and v > 0:
                # Fixed at entry so that volatility drift causes no extra trades.
                held = float(min(1.0, 0.25 / v))
        position[i] = held

    return pd.Series(position, index=bars.index)
