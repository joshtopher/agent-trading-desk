import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    mret = mkt.pct_change()
    vol20 = ret.rolling(20, min_periods=15).std()
    vol60 = ret.rolling(60, min_periods=40).std()
    mvol20 = mret.rolling(20, min_periods=15).std()
    mvol60 = mret.rolling(60, min_periods=40).std()

    # five-day move measured in units of normal volatility; the volatility is
    # taken from before the move so the selloff does not hide itself
    stock_z = close.pct_change(5) / (vol60.shift(5) * np.sqrt(5))
    mkt_z = mkt.pct_change(5) / (mvol60.shift(5) * np.sqrt(5))

    # long-term health of the stock and of the market
    stock_up = close > close.rolling(150, min_periods=100).mean()
    mkt_up = mkt > mkt.rolling(200, min_periods=100).mean()

    market_washout = (mkt_z < -1.0) & stock_up
    own_washout = (stock_z < -1.3) & stock_up & mkt_up
    entry = (market_washout | own_washout).fillna(False).to_numpy()

    # size: smaller for jumpy stocks, jumpy markets and weak markets
    size = (0.018 / vol20).clip(upper=1.0)
    calm = (0.011 / mvol20).clip(upper=1.0)
    size = size * calm * pd.Series(np.where(mkt_up, 1.0, 0.6), index=bars.index)
    size = size.fillna(0.0).to_numpy()

    z = stock_z.to_numpy()
    max_hold = 15
    out = np.zeros(len(bars))
    held = 0
    weight = 0.0
    for i in range(len(bars)):
        if weight > 0.0:
            held += 1
            bounced = held >= 3 and z[i] > 0.8
            if bounced or held >= max_hold:
                weight = 0.0
                held = 0
        if weight == 0.0 and entry[i]:
            # size is fixed at entry to avoid paying costs on small resizes
            weight = round(float(size[i]) * 4) / 4
            held = 0
        out[i] = weight

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
