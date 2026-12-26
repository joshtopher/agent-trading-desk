import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    trend = close.rolling(200).mean()

    # Entry: healthy market and a healthy, not-lagging stock.
    mkt_up = mkt > mkt.rolling(200).mean()
    stock_up = (close > trend) & (bars["xs_rank_126"] >= 0.4)
    enter = (mkt_up & stock_up).to_numpy()

    # Exit: the stock's own long trend is clearly broken.
    broken = (close < trend * 0.95).to_numpy()

    # Size down volatile names; fixed at entry to avoid daily churn.
    vol = close.pct_change().rolling(20).std()
    size = (0.01 / vol).clip(upper=1.0).fillna(0.0).to_numpy()

    out = np.zeros(len(bars))
    position = 0.0

    for i in range(len(bars)):
        if position == 0.0 and enter[i]:
            position = size[i]
        elif broken[i]:
            position = 0.0
        out[i] = position

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
