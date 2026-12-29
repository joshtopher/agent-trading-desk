import numpy as np
import pandas as pd

BASE = 0.75        # steady weight in a calm stock and a healthy market
REDUCED = 0.5      # multiplier in a weak market
MARKET_DAYS = 200
VOL_DAYS = 63
TARGET_VOL = 0.30


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Market state: scale down (not off) when SPY is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(MARKET_DAYS, min_periods=MARKET_DAYS // 2).mean()
    healthy = pd.Series(np.where(mkt < mkt_avg, REDUCED, 1.0), index=bars.index)

    # Coarse volatility sizing, in quarter steps to avoid small trades.
    returns = bars["close"].pct_change()
    vol = returns.rolling(VOL_DAYS, min_periods=VOL_DAYS * 2 // 3).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    out = BASE * healthy * size
    return out.fillna(0.0).clip(0.0, 1.0)
