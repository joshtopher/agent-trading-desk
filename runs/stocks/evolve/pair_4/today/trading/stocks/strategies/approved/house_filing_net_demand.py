import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    index = bars.index

    def filings(column):
        if column in bars.columns:
            return bars[column].astype(float).fillna(0.0).clip(lower=0.0)
        return pd.Series(0.0, index=index)

    buys = filings("sig_congress_buys_30d")
    sells = filings("sig_congress_sells_30d")

    # Net direction of filed trades, shrunk toward zero when there are few.
    net = (buys - sells) / (buys + sells + 2.0)
    stock_size = (0.6 + 1.1 * net).clip(0.15, 1.0)

    # Market-wide risk throttle, using SPY only.
    market = bars["mkt_close"].astype(float)
    vol = market.pct_change().rolling(21, min_periods=21).std() * np.sqrt(252.0)
    throttle = (0.15 / vol).clip(0.35, 1.0).fillna(1.0)
    average = market.rolling(200, min_periods=100).mean()
    weak = market < average
    throttle = throttle.where(~weak, throttle * 0.7)

    target = (stock_size * throttle).clip(0.0, 1.0).fillna(0.0)

    # Trade only on meaningful changes, to keep costs low.
    held = 0.0
    out = []
    for value in target.to_numpy():
        if abs(value - held) >= 0.15:
            held = round(float(value) * 20.0) / 20.0
        out.append(held)

    return pd.Series(out, index=index, dtype=float).clip(0.0, 1.0)
