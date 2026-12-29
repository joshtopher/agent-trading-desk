import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Market state: scale down (not off) when SPY is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    healthy = pd.Series(np.where(mkt < mkt_avg, 0.35, 1.0), index=bars.index)

    # Coarse volatility sizing, in quarter steps to avoid small trades.
    returns = bars["close"].pct_change()
    vol = returns.rolling(63, min_periods=42).std() * np.sqrt(252)
    size = (0.30 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    out = healthy * size
    return out.fillna(0.0).clip(0.0, 1.0)
