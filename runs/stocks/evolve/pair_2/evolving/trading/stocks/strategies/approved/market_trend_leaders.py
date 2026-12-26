import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Healthy: market and stock in long uptrends, stock not a relative laggard.
    mkt_up = mkt > mkt.rolling(200).mean()
    stock_up = (close > close.rolling(200).mean()) & (bars["xs_rank_126"] >= 0.4)
    healthy = (mkt_up & stock_up).to_numpy()

    # Sticky exit: wait for the index to be soft before leaving.
    soft = (mkt <= mkt.rolling(5).mean()).to_numpy()

    # Size down volatile names; fixed at entry to avoid daily churn.
    vol = close.pct_change().rolling(20).std()
    size = (0.02 / vol).clip(upper=1.0).fillna(0.0).to_numpy()

    out = np.zeros(len(bars))
    position = 0.0

    for i in range(len(bars)):
        if position == 0.0 and healthy[i]:
            position = size[i]
        elif position > 0.0 and not healthy[i] and soft[i]:
            position = 0.0

        out[i] = position

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
