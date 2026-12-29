import numpy as np
import pandas as pd

TREND_DAYS = 200     # long trend for both the stock and the market
DIP_DAYS = 10        # a dip is a close below this average
VOL_DAYS = 60        # volatility window for sizing
DAILY_VOL = 0.015    # names more volatile than this get less capital
BREAK = 0.95         # trend is broken this far below the long average


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    trend = close.rolling(TREND_DAYS).mean()
    mkt_trend = mkt.rolling(TREND_DAYS).mean()

    dip = close < close.rolling(DIP_DAYS).mean()
    entry = (dip & (close > trend) & (mkt > mkt_trend)).to_numpy()
    broken = ((close < BREAK * trend) | (mkt < BREAK * mkt_trend)).to_numpy()

    # Size is set once at entry, so holding a position costs nothing extra.
    vol = close.pct_change().rolling(VOL_DAYS).std()
    size = (DAILY_VOL / vol).clip(upper=1.0).to_numpy()

    position = np.zeros(len(bars))
    held = 0.0
    for i in range(len(bars)):
        if held > 0:
            if broken[i]:
                held = 0.0
        elif entry[i] and np.isfinite(size[i]):
            held = float(size[i])
        position[i] = held

    return pd.Series(position, index=bars.index)
