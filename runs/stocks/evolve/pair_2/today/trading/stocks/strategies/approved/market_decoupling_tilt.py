import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"]
    mkt_ret = mkt.pct_change()

    # How tightly the stock moves with the market, against its own past year
    corr = ret.rolling(63, min_periods=63).corr(mkt_ret)
    corr = corr.replace([np.inf, -np.inf], np.nan)
    usual = corr.rolling(252, min_periods=126).mean()
    decoupling = (usual - corr).rolling(10, min_periods=1).mean()

    # 0.5 when coupling is normal or unknown, higher when the stock is on its own
    score = (0.5 + 2.5 * decoupling).clip(0.0, 1.0).fillna(0.5)

    # Fixed risk budget per name
    vol = ret.rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (0.20 / vol).clip(upper=1.0)

    # Smaller book while the market is below its long average
    long_avg = mkt.rolling(200, min_periods=100).mean()
    gate = pd.Series(np.where(mkt < long_avg, 0.5, 1.0), index=bars.index)

    target = (size * (0.15 + 0.75 * score) * gate).fillna(0.0).clip(0.0, 1.0)

    # Trade only when the target has moved enough to be worth the cost
    held = 0.0
    out = np.zeros(len(target))
    for i, value in enumerate(target.to_numpy()):
        if value == 0.0 or abs(value - held) >= 0.08:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index)
